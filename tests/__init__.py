# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Repository-local test package.

Keeps absolute imports under tests bound to this checkout when verl is also
installed from its sibling source tree.
"""

from __future__ import annotations


def free_local_port() -> int:
    """Pick a free local TCP port outside the Linux ephemeral range.

    Binding port 0 and closing the socket before spawning a worker leaves a
    window where the OS can hand the same port to another process (or an
    outbound connection), causing intermittent TCPStore ``EADDRINUSE``
    failures. Randomizing in the non-ephemeral range and verifying each bind
    removes the collision with ephemeral client sockets while still failing
    over when a port is occupied.
    """
    import secrets
    import socket

    for _ in range(100):
        port = 20000 + secrets.randbelow(10000)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
        return int(port)
    raise RuntimeError("no free non-ephemeral local TCP port available")
