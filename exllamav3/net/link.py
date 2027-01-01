from __future__ import annotations

import hashlib
import hmac
import json
import os
import socket
import struct
import time
from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple

import torch


MAGIC = b"EXL3"

# magic(4s) cmd(H) flags(H) bsz(I) seq_len(I) past_len(I) payload_bytes(Q)
# little-endian, no padding: 28 bytes
HEADER = struct.Struct("<4sHHIIIQ")

# Socket send/receive buffer size, bytes, both directions
SOCK_BUF = 4 * 1024 * 1024

# Minimum key file size for HMAC-SHA256 authentication
MIN_KEY_BYTES = 32

# Length of the HMAC-SHA256 tag appended to authenticated payloads
TAG_BYTES = 32

# Length of the random nonce exchanged during the authenticated handshake
NONCE_BYTES = 32


class Cmd(IntEnum):
    """Packet commands"""

    HELLO = 1     # handshake; payload carries a random nonce
    AUTH = 2      # handshake; payload carries the HMAC proving the shared key
    TENSOR = 3    # bfloat16 (bsz, seq_len, hidden) tensor
    CONTROL = 4   # stream control; FLAG_RESET drops sequence state
    PING = 5      # liveness probe; the peer answers it with a PONG
    PONG = 6
    HOP = 7       # two-box: hidden state handed from the front to the back box
    RESET = 8     # two-box: open a new dialogue; the back clears the slot's KV cache
    TOKEN = 9     # two-box: sampled next-token ids, int32 (bsz, 1)
    LOGITS = 10   # two-box: bfloat16 logits (bsz, 1, vocab) for the debug / KL-test path


FLAG_AUTH = 0x01     # payload is followed by a 32-byte HMAC-SHA256 tag
FLAG_RESET = 0x02    # CONTROL: reset sequence state
FLAG_LAST = 0x04     # HOP: final prefill chunk or decode step; the back answers with TOKEN/LOGITS
FLAG_CFG = 0x08      # HOP: payload carries a JSON sample configuration
FLAG_META = 0x10     # HOP: payload carries batch metadata (slot ids, cache_seqlens, block_table)


class _Raw(NamedTuple):
    cmd: Cmd
    flags: int
    bsz: int
    seq_len: int
    past_len: int
    payload: bytes


@dataclass
class Packet:
    """
    One received packet. TENSOR, HOP and LOGITS packets also carry `tensor`, materialized on
    the device the caller named in recv_packet(); a HOP carrying FLAG_CFG also carries the
    parsed `sample_cfg`; a HOP carrying FLAG_META also carries the batch metadata the front
    sent with it: `slot_ids` ([bsz] int32), `cache_seqlens` ([bsz] int32) and `block_table`
    ([bsz, max_blocks] int32)
    """

    cmd: Cmd
    flags: int
    bsz: int
    seq_len: int
    past_len: int
    payload: bytes = b""
    tensor: torch.Tensor | None = None
    sample_cfg: dict | None = None
    slot_ids: torch.Tensor | None = None
    cache_seqlens: torch.Tensor | None = None
    block_table: torch.Tensor | None = None


class Exl3Link:
    """
    Binary TCP transport between the two boxes of a split deployment.

    Roles:
      front - client side (the box running the embedding and the output layers). connect()
              waits for the back to come up, and send_tensor() reconnects and resends once
              when a send hits a dead socket.
      back - server side (the box running the first layers). listen() opens the accepting
              socket, accept_next() takes the next front connection and handshakes it; the
              listen socket stays open for further accepts.

    Wire format: every packet is the fixed 28-byte HEADER (magic b"EXL3", cmd, flags, bsz,
    seq_len, past_len, payload_bytes) followed by its payload. TENSOR packets carry a
    bfloat16 (bsz, seq_len, hidden) tensor; recv_packet() materializes it on the device the
    caller names, which matters on the back because the layer consuming the state may not
    live on cuda:0.

    With key_file set (a file of at least MIN_KEY_BYTES bytes), every packet in both
    directions carries an HMAC-SHA256 tag over header+payload, and the handshake proves the
    key with a nonce exchange before any data moves.

    Sockets are always TCP_NODELAY with SOCK_BUF-byte send/receive buffers: a handoff is
    either a small control packet or a whole hidden state, and delayed ACKs or a small
    window would stall the layer-to-layer pipeline.
    """

    def __init__(
        self,
        role: str,
        host: str | None = None,
        port: int = 0,
        key_file: str | None = None,
        handshake_timeout: float = 60.0,
        verbose: bool = False,
    ):
        """
        :param role:
            "front" (client) or "back" (server)

        :param host:
            front: the back's address (default 127.0.0.1). back: the bind address
            (default 0.0.0.0)

        :param port:
            front: the back's port. back: the port to bind; 0 lets the OS pick a free one,
            readable from self.port after listen()

        :param key_file:
            Optional path to the shared HMAC-SHA256 key, at least MIN_KEY_BYTES bytes. Both
            sides must use the same file

        :param handshake_timeout:
            Seconds the handshake waits for the peer's side of the exchange

        :param verbose:
            Print connection events
        """

        assert role in ("front", "back"), f"Exl3Link role must be 'front' or 'back', got {role!r}"
        self.role = role
        if host is None:
            host = "127.0.0.1" if role == "front" else "0.0.0.0"
        self.host = host
        self.port = port
        self.handshake_timeout = handshake_timeout
        self.verbose = verbose

        self._key: bytes | None = None
        if key_file is not None:
            with open(key_file, "rb") as f:
                key = f.read()
            if len(key) < MIN_KEY_BYTES:
                raise ValueError(
                    f"Exl3Link: key_file {key_file!r} must hold at least {MIN_KEY_BYTES} bytes, got {len(key)}"
                )
            self._key = key

        self._sock: socket.socket | None = None
        self._server: socket.socket | None = None
        self._peer: tuple | None = None
        self._connected = False


    @staticmethod
    def _apply_socket_opts(sock: socket.socket):
        # No delayed ACKs: a packet is either a small control or a whole hidden state, and
        # coalescing waits would stall the layer handoff
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, SOCK_BUF)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, SOCK_BUF)


    def connect(
        self,
        timeout: float | None = None,
        retry_interval: float = 1.0,
        connect_timeout: float = 30.0,
    ) -> Exl3Link:
        """
        Connect to the back and handshake. Waits for the back to come up, retrying every
        retry_interval seconds; timeout=None waits forever. Closes any socket left over from
        a previous connection first.
        """

        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            self._close_sock()
            try:
                sock = socket.create_connection((self.host, self.port), timeout = connect_timeout)
                self._apply_socket_opts(sock)
                self._sock = sock
                self._peer = sock.getpeername()
                self._handshake(
                    client = True,
                    timeout = None if deadline is None else max(1.0, deadline - time.monotonic()),
                )
                self._connected = True
                if self.verbose:
                    print(f" -- Exl3Link: front connected to {self._peer}")
                return self
            except OSError as e:
                self._close_sock()
                if deadline is not None and time.monotonic() >= deadline:
                    raise
                if self.verbose:
                    print(f" -- Exl3Link: back not up yet ({e!r}), retrying in {retry_interval} s")
                time.sleep(retry_interval)


    def listen(self, backlog: int = 8) -> Exl3Link:
        """
        Open the accepting socket. With port=0 the OS picks a free port; read it back from
        self.port. Idempotent: a second call is a no-op.
        """

        if self._server is not None:
            return self
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._apply_socket_opts(sock)
        sock.bind((self.host, self.port))
        sock.listen(backlog)
        self._server = sock
        self.port = sock.getsockname()[1]
        if self.verbose:
            print(f" -- Exl3Link: back listening on {self.host}:{self.port}")
        return self


    def accept_next(self, timeout: float | None = None) -> Exl3Link:
        """
        Accept the next front connection and handshake it. The listen socket stays open, so
        further connections can be taken with further accept_next() calls. timeout bounds the
        wait for a connection (None = block).
        """

        if self._server is None:
            raise RuntimeError("Exl3Link: call listen() before accept_next()")
        if timeout is not None:
            self._server.settimeout(timeout)
        try:
            conn, addr = self._server.accept()
        except socket.timeout:
            raise TimeoutError(f"Exl3Link: no front connected within {timeout} s") from None
        finally:
            self._server.settimeout(None)
        self._apply_socket_opts(conn)
        self._sock = conn
        self._peer = addr
        try:
            self._handshake(client = False, timeout = self.handshake_timeout)
        except BaseException:
            self._close_sock()
            raise
        self._connected = True
        if self.verbose:
            print(f" -- Exl3Link: back accepted {addr}")
        return self


    def _handshake(self, client: bool, timeout: float | None = None):
        self._sock.settimeout(timeout)
        try:
            nonce = os.urandom(NONCE_BYTES)
            self._send_raw(Cmd.HELLO, 0, nonce)
            peer = self._recv_raw()
            if peer.cmd != Cmd.HELLO:
                raise ConnectionError(f"Exl3Link: expected HELLO, got {peer.cmd!r}")
            if self._key is not None:
                # Both sides derive the same tag from (client nonce, server nonce) in that
                # fixed order; exchanging it proves both directions hold the shared key
                # before any data moves
                client_nonce, server_nonce = (nonce, peer.payload) if client else (peer.payload, nonce)
                expected = hmac.new(self._key, client_nonce + server_nonce, hashlib.sha256).digest()
                self._send_raw(Cmd.AUTH, 0, expected)
                auth = self._recv_raw()
                if auth.cmd != Cmd.AUTH or not hmac.compare_digest(auth.payload, expected):
                    raise ConnectionError("Exl3Link: HMAC auth failed (key mismatch?)")
        finally:
            if self._sock is not None:
                try:
                    self._sock.settimeout(None)
                except OSError:
                    pass


    def _send_raw(
        self,
        cmd: Cmd,
        flags: int,
        payload: bytes = b"",
        bsz: int = 0,
        seq_len: int = 0,
        past_len: int = 0,
    ):
        if self._key is not None:
            flags |= FLAG_AUTH
        header = HEADER.pack(MAGIC, int(cmd), flags, bsz, seq_len, past_len, len(payload))
        if self._key is not None:
            payload = payload + hmac.new(self._key, header + payload, hashlib.sha256).digest()
        self._sock.sendall(header + payload)


    def _recv_raw(self) -> _Raw:
        head = self._recv_exact(HEADER.size)
        magic, cmd, flags, bsz, seq_len, past_len, nbytes = HEADER.unpack(head)
        if magic != MAGIC:
            raise ConnectionError(f"Exl3Link: bad magic {magic!r} (is the peer an Exl3Link?)")
        tag_len = TAG_BYTES if flags & FLAG_AUTH else 0
        body = self._recv_exact(nbytes + tag_len)
        payload = body[:nbytes]
        if tag_len:
            if self._key is None:
                raise ConnectionError("Exl3Link: peer sent an authenticated packet but no key is configured")
            tag = body[nbytes:]
            expect = hmac.new(self._key, head + payload, hashlib.sha256).digest()
            if not hmac.compare_digest(tag, expect):
                raise ConnectionError("Exl3Link: HMAC verification failed (corrupted packet or key mismatch)")
        return _Raw(Cmd(cmd), flags, bsz, seq_len, past_len, payload)


    def _recv_exact(self, n: int) -> bytes:
        if n == 0:
            return b""
        chunks = []
        got = 0
        while got < n:
            chunk = self._sock.recv(min(1 << 20, n - got))
            if not chunk:
                raise ConnectionError("Exl3Link: connection closed by peer")
            chunks.append(chunk)
            got += len(chunk)
        return b"".join(chunks)


    def send_packet(
        self,
        cmd: Cmd,
        flags: int = 0,
        payload: bytes = b"",
        bsz: int = 0,
        seq_len: int = 0,
        past_len: int = 0,
    ):
        """Send one raw packet; see send_tensor for the tensor path"""
        self._send_raw(cmd, flags, payload, bsz = bsz, seq_len = seq_len, past_len = past_len)


    @staticmethod
    def _tensor_bytes(t: torch.Tensor, device: torch.device | str | int | None = None) -> bytes:
        if t.dim() < 3:
            raise ValueError(f"Exl3Link expects a tensor of at least 3 dims (bsz, seq_len, ...), got shape {tuple(t.shape)}")
        if device is not None:
            t = t.to(device)
        return t.contiguous().view(torch.uint8).contiguous().cpu().numpy().tobytes()


    def send_tensor(self, t: torch.Tensor, past_len: int = 0,
                    device: torch.device | str | int | None = None,
                    cmd: Cmd = Cmd.TENSOR):
        """
        Send a bfloat16 (bsz, seq_len, hidden) tensor. bsz, seq_len and past_len ride in the
        header (past_len typically carries the KV position the state belongs to). If `device`
        is given the tensor is moved there first. On the front, a send that hits a dead
        socket reconnects and resends once; on the back a failed send raises.
        """

        if t.dim() != 3:
            raise ValueError(f"Exl3Link TENSOR/LOGITS packets are 3-D (bsz, seq_len, hidden), got shape {tuple(t.shape)}")
        if t.dtype != torch.bfloat16:
            raise ValueError(f"Exl3Link TENSOR/LOGITS packets carry bfloat16, got {t.dtype}")
        raw = self._tensor_bytes(t, device)
        bsz, seq_len, _ = t.shape
        try:
            self._send_raw(cmd, 0, raw, bsz = bsz, seq_len = seq_len, past_len = past_len)
        except OSError:
            if self.role != "front":
                raise
            self._connected = False
            self.connect()
            self._send_raw(cmd, 0, raw, bsz = bsz, seq_len = seq_len, past_len = past_len)


    def send_hop(self, t: torch.Tensor, past_len: int = 0, last_step: bool = False,
                 sample_cfg: dict | None = None, cache_seqlens: torch.Tensor | None = None,
                 block_table: torch.Tensor | None = None, slot_ids: torch.Tensor | None = None):
        """
        CMD_HOP: hand an fp32 hidden state of at least 3 dims - (bsz, seq_len, hidden), or
        (bsz, seq_len, hc_mult, hidden) for hyper-connection stream stacks - from the front box
        to the back box. The dims beyond (bsz, seq_len) ride in the batch metadata as a trailing
        shape, so the back rebuilds the exact tensor. last_step marks the final prefill chunk or
        a decode step, so the back answers with a token (sample_cfg given) or raw logits
        (sample_cfg None).

        cache_seqlens ([bsz] int32), block_table ([bsz, max_blocks] int32) and slot_ids
        ([bsz] int32, defaults to row indices) ride along as batch metadata when given
        (FLAG_META), so the back updates exactly the KV slots and pages the front used - both
        sides stay in lock-step on a batch. sample_cfg switches the back to its sampler
        (CMD_TOKEN); without it the back returns raw logits (CMD_LOGITS).

        Wire layout with the optional sections: [tensor][cfg json][meta][u32 cfg_len]
        [u32 meta_len]; meta = [u32 max_blocks][slot_ids][cache_seqlens][block_table].

        A send that hits a dead socket reconnects and resends once on the front.
        """

        # The hop wire carries fp32: hyper-connection stream stacks must stay fp32 through the
        # back's fused residual kernels, and the front's residual stream is fp32 anyway
        t = t.float()
        raw = self._tensor_bytes(t)
        flags = FLAG_LAST if last_step else 0

        cfg_bytes = b""
        if sample_cfg is not None:
            flags |= FLAG_CFG
            cfg_bytes = json.dumps(sample_cfg).encode("utf-8")

        meta_bytes = b""
        if cache_seqlens is not None and block_table is not None:
            flags |= FLAG_META
            bsz = t.shape[0]
            block_table = block_table.to(torch.int32)
            cache_seqlens = cache_seqlens.to(torch.int32)
            if slot_ids is None:
                slot_ids = torch.arange(bsz, dtype = torch.int32)
            else:
                slot_ids = slot_ids.to(torch.int32)
            meta_bytes = struct.pack("<I", int(block_table.shape[1]))
            meta_bytes += slot_ids.contiguous().cpu().numpy().tobytes()
            meta_bytes += cache_seqlens.contiguous().cpu().numpy().tobytes()
            meta_bytes += block_table.contiguous().cpu().numpy().tobytes()
            # Trailing shape beyond (bsz, seq_len): a plain hidden state carries one dim,
            # hyper-connection streams carry e.g. (hc_mult, hidden). The receiver rebuilds the
            # tensor as (bsz, seq_len, *tail)
            tail = t.shape[2:]
            meta_bytes += struct.pack("<I", len(tail))
            for d in tail:
                meta_bytes += struct.pack("<I", int(d))

        if cfg_bytes or meta_bytes:
            raw = raw + cfg_bytes + meta_bytes + struct.pack("<II", len(cfg_bytes), len(meta_bytes))

        bsz, seq_len = t.shape[0], t.shape[1]
        try:
            self._send_raw(Cmd.HOP, flags, raw, bsz = bsz, seq_len = seq_len, past_len = past_len)
        except OSError:
            if self.role != "front":
                raise
            self._connected = False
            self.connect()
            self._send_raw(Cmd.HOP, flags, raw, bsz = bsz, seq_len = seq_len, past_len = past_len)


    def send_token(self, token_ids: torch.Tensor):
        """CMD_TOKEN: sampled next-token ids, int32, shape (bsz, 1) or (bsz,)"""
        t = token_ids.to(torch.int32).reshape(-1, 1).contiguous()
        self._send_raw(Cmd.TOKEN, 0, t.numpy().tobytes(), bsz = t.shape[0], seq_len = 1)


    def send_reset(self, slot_id: int = 0):
        """CMD_RESET: open a new dialogue; the back clears the KV cache of slot_id"""
        payload = struct.pack("<i", slot_id)
        try:
            self._send_raw(Cmd.RESET, 0, payload)
        except OSError:
            if self.role != "front":
                raise
            self._connected = False
            self.connect()
            self._send_raw(Cmd.RESET, 0, payload)


    def recv_packet(
        self,
        device: torch.device | str | int | None = None,
        timeout: float | None = None,
    ) -> Packet:
        """
        Read the next packet. PINGs are answered with a PONG and skipped. TENSOR and HOP
        packets come back as a bfloat16 (bsz, seq_len, hidden) tensor materialized on
        `device` (None = CPU); on the back, pass the device the consuming layer lives on - it
        is not necessarily cuda:0. timeout bounds the wait (None = block); a timeout
        mid-packet leaves the stream partial, so treat the connection as dead afterwards.
        """

        if timeout is not None:
            self._sock.settimeout(timeout)
        try:
            while True:
                raw = self._recv_raw()
                if raw.cmd == Cmd.PING:
                    self._send_raw(Cmd.PONG, 0)
                    continue
                pkt = Packet(
                    cmd = raw.cmd,
                    flags = raw.flags,
                    bsz = raw.bsz,
                    seq_len = raw.seq_len,
                    past_len = raw.past_len,
                    payload = raw.payload,
                )
                if raw.cmd in (Cmd.TENSOR, Cmd.HOP, Cmd.LOGITS):
                    payload = raw.payload
                    tail = None
                    if raw.cmd == Cmd.HOP and (raw.flags & (FLAG_CFG | FLAG_META)):
                        # Optional sections, self-delimiting via the 8-byte trailer:
                        # [tensor][cfg json][meta][u32 cfg_len][u32 meta_len]
                        cfg_len, meta_len = struct.unpack("<II", payload[-8:])
                        cut = len(payload) - 8 - meta_len - cfg_len
                        if raw.flags & FLAG_CFG:
                            pkt.sample_cfg = json.loads(payload[cut : cut + cfg_len].decode("utf-8"))
                        if raw.flags & FLAG_META:
                            meta = payload[cut + cfg_len : cut + cfg_len + meta_len]
                            max_blocks = struct.unpack("<I", meta[:4])[0]
                            off = 4
                            n = raw.bsz * 4
                            pkt.slot_ids = torch.frombuffer(bytearray(meta[off : off + n]), dtype = torch.int32).clone()
                            off += n
                            pkt.cache_seqlens = torch.frombuffer(bytearray(meta[off : off + n]), dtype = torch.int32).clone()
                            off += n
                            pkt.block_table = torch.frombuffer(
                                bytearray(meta[off : off + raw.bsz * max_blocks * 4]), dtype = torch.int32
                            ).view(raw.bsz, max_blocks).clone()
                            off += raw.bsz * max_blocks * 4
                            # Optional trailing-shape section [u32 n_tail][u32 dims...]; absent
                            # for old senders, in which case the tensor is plain 3-D
                            if off + 4 <= len(meta):
                                n_tail = struct.unpack("<I", meta[off : off + 4])[0]
                                off += 4
                                tail = [
                                    struct.unpack("<I", meta[off + 4 * i : off + 4 * i + 4])[0]
                                    for i in range(n_tail)
                                ]
                        payload = payload[:cut]
                    pkt.tensor = self._materialize(
                        payload, raw.bsz, raw.seq_len, tail, device,
                        dtype = torch.float32 if raw.cmd == Cmd.HOP else torch.bfloat16,
                    )
                return pkt
        finally:
            if self._sock is not None:
                try:
                    self._sock.settimeout(None)
                except OSError:
                    pass


    @staticmethod
    def _materialize(
        payload: bytes,
        bsz: int,
        seq_len: int,
        tail: list[int] | None,
        device: torch.device | str | int | None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        per_row = bsz * seq_len
        itemsize = torch.empty(0, dtype = dtype).element_size()
        if per_row <= 0 or len(payload) % (per_row * itemsize) != 0:
            raise ValueError(
                f"Exl3Link: TENSOR payload of {len(payload)} bytes does not fit the header "
                f"(bsz={bsz}, seq_len={seq_len})"
            )
        flat = len(payload) // (per_row * itemsize)
        if tail:
            prod = 1
            for d in tail:
                prod *= d
            if prod != flat:
                raise ValueError(
                    f"Exl3Link: trailing shape {tuple(tail)} does not match the payload "
                    f"({flat} elements per row)"
                )
            shape = (bsz, seq_len, *tail)
        else:
            shape = (bsz, seq_len, flat)
        buf = torch.frombuffer(bytearray(payload), dtype = torch.uint8).clone()
        t = buf.view(dtype).view(shape)
        if device is not None:
            t = t.to(device)
        return t


    def ping(self):
        """Send a liveness probe; the peer's recv_packet() answers it with a PONG"""
        self._send_raw(Cmd.PING, 0)


    def close(self, server: bool = False):
        """
        Close the connection. With server=True also close the back's listen socket. Closing
        lingers zero (RST instead of FIN), so the peer fails fast on its next write - which
        is what the front's reconnect loop relies on after a back restart.
        """

        self._close_sock()
        self._connected = False
        if server and self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass
            self._server = None


    def _close_sock(self):
        if self._sock is not None:
            sock = self._sock
            self._sock = None
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass


    @property
    def connected(self) -> bool:
        return self._connected and self._sock is not None


    @property
    def peer(self) -> tuple | None:
        return self._peer


    def __enter__(self) -> Exl3Link:
        return self


    def __exit__(self, *exc):
        self.close(server = True)