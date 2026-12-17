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
"""Stage the rolling-capture metadata bridge in job-local Uni-Agent and verl."""

import argparse
import hashlib
import os
from pathlib import Path

_CAPTURE_ROOT = "SPECO_ONLINE_ROLLOUT_HIDDEN_DIR"
_SESSION_HINT = "speco_online_rollout_session"
_CAPTURE_PLAN = "speco_online_rollout_hidden"
_SESSION_FIELD = "_speco_rollout_hidden_session"


def rollout_session_sampling_params(params, session_id):
    """Tag a generation request without mutating shared gateway defaults."""
    if not os.getenv(_CAPTURE_ROOT):
        return params
    extra = dict(params.get("extra_args") or {})
    extra[_SESSION_HINT] = session_id
    return {**params, "extra_args": extra}


def bind_rolling_capture_target(sampling_params, target_revision):
    """Bind the session to the revision admitted by the serving replica."""
    if not os.getenv(_CAPTURE_ROOT):
        return
    extra = dict(sampling_params.extra_args or {})
    session = extra.pop(_SESSION_HINT, None)
    if session is not None:
        extra[_CAPTURE_PLAN] = (session, target_revision)
        sampling_params.extra_args = extra


def rollout_session_trajectory_fields(session_id):
    if os.getenv(_CAPTURE_ROOT):
        return {_SESSION_FIELD: session_id}
    return {}


_GENERATE_REQUEST = (
    "                output = await backend.generate(\n"
    "                    request_id=self.handle.session_id,\n"
    "                    prompt_ids=encoded.context_ids,\n"
    "                    sampling_params=encoded.sampling_params,\n"
)
_TRAJECTORY_FIELDS = "        trajectory_extra_fields: dict[str, Any] = {}\n"
_ADMITTED_REQUEST = (
    "        rejected = await self._park_until_admitted(request_id)\n"
    "        if rejected is not None:\n"
    "            return rejected\n"
)


def _stage_source(path, edits):
    source = path.read_text(encoding="utf-8")
    fingerprint = hashlib.sha256(source.encode()).hexdigest()[:12]
    for name, old, new in edits:
        patched = source.count(new)
        # The patched admission block includes the original guard.
        original = source.count(old) - patched * new.count(old)
        if patched == 1 and original == 0:
            continue
        if patched or original != 1:
            raise ValueError(
                f"Unsupported rolling-capture bridge source: {path} "
                f"(sha256={fingerprint}, anchor={name}, original={original}, "
                f"patched={patched}). Check the staged Uni-Agent and verl revisions."
            )
        source = source.replace(old, new, 1)
    compile(source, str(path), "exec")
    return source


def stage_session_bridge(uni_agent, verl):
    session = uni_agent / "gateway/session/session.py"
    server = verl / "workers/rollout/vllm_rollout/vllm_async_server.py"
    session_source = _stage_source(
        session,
        (
            (
                "generate_request",
                _GENERATE_REQUEST,
                "                from verl_speco.integration.uni_agent_rollout_bridge import rollout_session_sampling_params\n"
                "\n"
                + _GENERATE_REQUEST.replace(
                    "sampling_params=encoded.sampling_params,",
                    "sampling_params=rollout_session_sampling_params(encoded.sampling_params, self.handle.session_id),",
                ),
            ),
            (
                "trajectory_fields",
                _TRAJECTORY_FIELDS,
                "        from verl_speco.integration.uni_agent_rollout_bridge import rollout_session_trajectory_fields\n"
                "\n"
                "        trajectory_extra_fields = rollout_session_trajectory_fields(self.handle.session_id)\n",
            ),
        ),
    )
    server_source = _stage_source(
        server,
        (
            (
                "admitted_request",
                _ADMITTED_REQUEST,
                _ADMITTED_REQUEST
                + "        from verl_speco.integration.uni_agent_rollout_bridge import bind_rolling_capture_target\n"
                "\n"
                "        bind_rolling_capture_target(sampling_params, self.global_steps)\n",
            ),
        ),
    )
    session.write_text(session_source, encoding="utf-8")
    server.write_text(server_source, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uni-agent", type=Path, required=True)
    parser.add_argument("--verl", type=Path, required=True)
    args = parser.parse_args()
    stage_session_bridge(args.uni_agent, args.verl)
    print("SPECO_ROLLING_SESSION_BRIDGE_STAGED", flush=True)


if __name__ == "__main__":
    main()
