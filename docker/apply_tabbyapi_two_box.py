#!/usr/bin/env python3
"""
Patch the TabbyAPI exllamav3 backend (backends/exllamav3/model.py) for two-box support.

Idempotent: re-running on an already-patched file is a no-op. Three insertions:

  1. `import os` next to the other stdlib imports.
  2. In the `ExllamaV3Container.create` classmethod, right after
     `self.model = Model.from_config(self.config)`: read the EXL3_TB_* environment
     variables, build an Exl3Link and call `model.setup_two_box(role, split_layer,
     link)` so the front node keeps only the embedding and layers [0, K). The link
     is stored on `self.tb_link` (front only; the back node is served by
     serve_back.py instead of TabbyAPI).
  3. In `load_model_sync`, after the `self.model.load_gen(...)` loop: connect the
     link. This runs inside the load threadpool, before the warmup passes, so the
     warmup's hidden states can hop to the back box.

Usage:
    python apply_tabbyapi_two_box.py /path/to/tabbyAPI-src/backends/exllamav3/model.py
"""

import sys


IMPORT_ANCHOR = "import gc\nimport inspect\n"
IMPORT_REPLACEMENT = "import gc\nimport os\nimport inspect\n"

CREATE_ANCHOR = "        self.model = Model.from_config(self.config)\n"
CREATE_BLOCK = CREATE_ANCHOR + """
        # Two-box split (env-driven): EXL3_TB_ROLE=front + EXL3_TB_SPLIT_LAYER=K keeps
        # only the embedding and layers [0, K) on this node and links it to the back box
        # serving layers [K, N) + head over TCP. The link connects after the model load
        # (see load_model_sync), so the warmup passes can hop hidden states to it.
        self.tb_link = None
        _tb_role = os.environ.get("EXL3_TB_ROLE")
        if _tb_role:
            from exllamav3.net.link import Exl3Link
            _tb_link = Exl3Link(
                _tb_role,
                host = os.environ.get("EXL3_TB_HOST", "127.0.0.1"),
                port = int(os.environ.get("EXL3_TB_PORT", "25000")),
                key_file = os.environ.get("EXL3_TB_KEY_FILE") or None,
            )
            self.model.setup_two_box(
                _tb_role,
                int(os.environ.get("EXL3_TB_SPLIT_LAYER", "0")),
                link = _tb_link,
            )
            if _tb_role == "front":
                self.tb_link = _tb_link
"""

LOAD_ANCHOR = """            draft_model=self.draft_model if self.use_draft_model else None,
        ):
            if value:
                yield value
"""
LOAD_BLOCK = LOAD_ANCHOR + """
        # Two-box front: connect to the back node now that this node's layers are loaded.
        # This runs inside the load threadpool; the warmup passes that follow hop their
        # hidden states to the back over this link
        if getattr(self, "tb_link", None) is not None:
            self.tb_link.connect()
"""


def patch(path: str) -> None:
    with open(path, "r", encoding = "utf-8") as f:
        src = f.read()

    if "EXL3_TB_ROLE" in src:
        print(f"already patched: {path}")
        return

    for name, anchor in (("import", IMPORT_ANCHOR), ("create", CREATE_ANCHOR), ("load", LOAD_ANCHOR)):
        n = src.count(anchor)
        assert n == 1, f"anchor '{name}' matched {n} times (expected 1) in {path}"

    src = src.replace(IMPORT_ANCHOR, IMPORT_REPLACEMENT, 1)
    src = src.replace(CREATE_ANCHOR, CREATE_BLOCK, 1)
    src = src.replace(LOAD_ANCHOR, LOAD_BLOCK, 1)

    with open(path, "w", encoding = "utf-8") as f:
        f.write(src)
    print(f"patched: {path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    patch(sys.argv[1])