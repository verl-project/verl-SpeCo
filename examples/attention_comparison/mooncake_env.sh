#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Source in BOTH teacher and training terminals; same master/protocol settings.
export SPECO_VLLM_HIDDEN_STATES_STORE=mooncake
export SPECO_TQ_STORAGE_BACKEND=MooncakeStore
export SPECO_TQ_MOONCAKE_MASTER=${SPECO_TQ_MOONCAKE_MASTER:-127.0.0.1:50051}
export SPECO_TQ_MOONCAKE_METADATA_SERVER=${SPECO_TQ_MOONCAKE_METADATA_SERVER:-P2PHANDSHAKE}
export SPECO_TQ_MOONCAKE_PROTOCOL=${SPECO_TQ_MOONCAKE_PROTOCOL:-tcp}
export SPECO_TQ_MOONCAKE_AUTO_INIT=false
