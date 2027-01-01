"""
Standalone check for exllamav3.net.link.Exl3Link.

Uses only CPU torch and loopback sockets, so it runs on a dev machine as well as on the
test stand. Run it directly:

    python tests/test_link.py

or under pytest:

    pytest tests/test_link.py

Checks:
  - bf16 [1, 16, 4096] roundtrip without auth: header fields and bit-exact payload
  - the same roundtrip with HMAC-SHA256 auth from a key file
  - a key mismatch is rejected during the handshake
  - a short key file is refused at construction
  - several tensors in a row keep their order
  - a dead socket triggers the front's automatic reconnect
  - PING / PONG liveness
  - the two-box hop protocol: CMD_HOP (flags, past_len, sample_cfg), CMD_TOKEN, CMD_RESET
  - (GPU stand only) recv_packet(device="cuda:0") places the tensor on the named device
"""

import contextlib
import os
import sys
import tempfile
import threading
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from exllamav3.net.link import Cmd, Exl3Link, FLAG_AUTH, FLAG_LAST


SHAPE = (1, 16, 4096)


@contextlib.contextmanager
def _keyfile(content: bytes):
    fd, path = tempfile.mkstemp(prefix = "exl3_link_key_")
    with os.fdopen(fd, "wb") as f:
        f.write(content)
    try:
        yield path
    finally:
        os.unlink(path)


def _make_pair(key_front = None, key_back = None):
    """back listens on a free loopback port, front connects; both handshakes complete"""
    back = Exl3Link("back", host = "127.0.0.1", port = 0, key_file = key_back)
    back.listen()
    front = Exl3Link("front", host = "127.0.0.1", port = back.port, key_file = key_front)
    errors = []

    def _accept():
        try:
            back.accept_next(timeout = 10)
        except BaseException as e:
            errors.append(e)

    th = threading.Thread(target = _accept, daemon = True)
    th.start()
    try:
        front.connect(timeout = 10)
    except BaseException:
        th.join(20)
        raise
    th.join(20)
    if errors:
        raise errors[0]
    return front, back


def _close(front, back):
    front.close(server = True)
    back.close(server = True)


def test_tensor_roundtrip():
    front, back = _make_pair()
    try:
        t = torch.randn(*SHAPE).to(torch.bfloat16)
        front.send_tensor(t, past_len = 42)
        pkt = back.recv_packet(timeout = 10)
        assert pkt.cmd == Cmd.TENSOR
        assert (pkt.bsz, pkt.seq_len, pkt.past_len) == (1, 16, 42)
        assert pkt.tensor is not None
        assert pkt.tensor.dtype == torch.bfloat16
        assert tuple(pkt.tensor.shape) == SHAPE
        assert torch.equal(pkt.tensor, t)
    finally:
        _close(front, back)


def test_tensor_roundtrip_auth():
    with _keyfile(os.urandom(32)) as key:
        front, back = _make_pair(key_front = key, key_back = key)
        try:
            t = torch.randn(*SHAPE).to(torch.bfloat16)
            front.send_tensor(t, past_len = 7)
            pkt = back.recv_packet(timeout = 10)
            assert pkt.flags & FLAG_AUTH
            assert pkt.tensor is not None
            assert torch.equal(pkt.tensor, t)
        finally:
            _close(front, back)


def test_key_mismatch():
    with _keyfile(b"k" * 32) as k1, _keyfile(b"j" * 32) as k2:
        back = Exl3Link("back", host = "127.0.0.1", port = 0, key_file = k1)
        back.listen()
        front = Exl3Link("front", host = "127.0.0.1", port = back.port, key_file = k2)
        back_errors, front_errors = [], []

        def _accept():
            try:
                back.accept_next(timeout = 10)
            except BaseException as e:
                back_errors.append(e)

        def _connect():
            try:
                front.connect(timeout = 4, retry_interval = 0.2)
            except BaseException as e:
                front_errors.append(e)

        ta = threading.Thread(target = _accept, daemon = True)
        tc = threading.Thread(target = _connect, daemon = True)
        ta.start()
        tc.start()
        ta.join(20)
        tc.join(20)
        assert back_errors, "back accepted a mismatched key"
        assert front_errors, "front accepted a mismatched key"
        _close(front, back)


def test_short_key_rejected():
    with _keyfile(b"0123456789abcdef") as key:   # 16 bytes < 32
        try:
            Exl3Link("front", key_file = key)
        except ValueError:
            pass
        else:
            raise AssertionError("a 16-byte key file should be refused")


def test_multiple_tensors():
    front, back = _make_pair()
    try:
        ts = [torch.randn(*SHAPE).to(torch.bfloat16) for _ in range(3)]
        for i, t in enumerate(ts):
            front.send_tensor(t, past_len = i)
        for i, t in enumerate(ts):
            pkt = back.recv_packet(timeout = 10)
            assert pkt.cmd == Cmd.TENSOR
            assert pkt.past_len == i
            assert torch.equal(pkt.tensor, t)
    finally:
        _close(front, back)


def test_front_reconnects():
    front, back = _make_pair()
    try:
        t1 = torch.randn(*SHAPE).to(torch.bfloat16)
        front.send_tensor(t1)
        pkt = back.recv_packet(timeout = 10)
        assert torch.equal(pkt.tensor, t1)

        # the back drops the connection but keeps listening
        back.close()
        time.sleep(0.3)

        errors = []

        def _accept():
            try:
                back.accept_next(timeout = 10)
            except BaseException as e:
                errors.append(e)

        th = threading.Thread(target = _accept, daemon = True)
        th.start()

        # the front's send hits the dead socket, reconnects and resends on its own
        t2 = torch.randn(*SHAPE).to(torch.bfloat16)
        front.send_tensor(t2)
        th.join(20)
        assert not errors, errors

        pkt = back.recv_packet(timeout = 10)
        assert torch.equal(pkt.tensor, t2)
    finally:
        _close(front, back)


def test_ping_pong():
    front, back = _make_pair()
    try:
        front.ping()

        # the back's recv consumes the PING and answers it with a PONG, then keeps waiting
        def _service():
            try:
                back.recv_packet(timeout = 1)
            except (OSError, TimeoutError):
                pass

        th = threading.Thread(target = _service, daemon = True)
        th.start()

        pkt = front.recv_packet(timeout = 5)
        assert pkt.cmd == Cmd.PONG
        th.join(5)
    finally:
        _close(front, back)


def test_hop_and_token():
    front, back = _make_pair()
    try:
        # Last-step hop with a sample config: the back sees the tensor, past_len, FLAG_LAST
        # and the parsed cfg
        t = torch.randn(*SHAPE).to(torch.bfloat16)
        front.send_hop(t, past_len = 128, last_step = True, sample_cfg = {"temp": 0.7, "top_p": 0.9})
        pkt = back.recv_packet(timeout = 10)
        assert pkt.cmd == Cmd.HOP
        assert pkt.flags & FLAG_LAST
        assert pkt.past_len == 128
        assert pkt.tensor is not None
        assert pkt.tensor.dtype == torch.float32   # the hop wire carries fp32
        assert torch.equal(pkt.tensor, t.float())
        assert pkt.sample_cfg == {"temp": 0.7, "top_p": 0.9}

        # Intermediate hop: same wire, no FLAG_LAST, no cfg
        front.send_hop(t, past_len = 0, last_step = False)
        pkt = back.recv_packet(timeout = 10)
        assert pkt.cmd == Cmd.HOP
        assert not (pkt.flags & FLAG_LAST)
        assert pkt.sample_cfg is None

        # Token answer, int32 (bsz, 1): the back answers the front's hop with it
        back.send_token(torch.tensor([[7]], dtype = torch.int32))
        pkt = front.recv_packet(timeout = 10)
        assert pkt.cmd == Cmd.TOKEN
        assert torch.frombuffer(bytearray(pkt.payload), dtype = torch.int32).tolist() == [7]

        # Logits answer, bf16 (bsz, 1, vocab)
        logits = torch.randn(1, 1, 64).to(torch.bfloat16)
        back.send_tensor(logits, cmd = Cmd.LOGITS)
        pkt = front.recv_packet(timeout = 10)
        assert pkt.cmd == Cmd.LOGITS
        assert pkt.tensor is not None
        assert torch.equal(pkt.tensor, logits)

        # Dialogue reset
        front.send_reset(0)
        pkt = back.recv_packet(timeout = 10)
        assert pkt.cmd == Cmd.RESET
    finally:
        _close(front, back)


def test_recv_on_device():
    if not torch.cuda.is_available():
        print("       (no CUDA here, device placement skipped)")
        return
    front, back = _make_pair()
    try:
        t = torch.randn(*SHAPE).to(torch.bfloat16)
        front.send_tensor(t)
        pkt = back.recv_packet(device = "cuda:0", timeout = 10)
        assert pkt.tensor is not None
        assert pkt.tensor.device.type == "cuda"
        assert torch.equal(pkt.tensor.cpu(), t)
    finally:
        _close(front, back)


def main():
    names = [n for n in globals() if n.startswith("test_")]
    failures = 0
    for name in names:
        fn = globals()[name]
        t0 = time.time()
        try:
            fn()
        except BaseException as e:
            failures += 1
            print(f"FAIL  {name}: {e!r}")
            traceback.print_exc()
        else:
            print(f"ok    {name}  ({time.time() - t0:.2f} s)")
    print(f"\n{len(names) - failures}/{len(names)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())