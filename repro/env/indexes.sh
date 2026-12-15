# Sourced by rebuild_env.sh and check_pins.sh. Input: ENV_NAME. Sets PY and OPTS.
#
# A freeze alone cannot rebuild these environments. torch carries a local version
# (+cu128, +cu130) that only the PyTorch index has, and torch-scatter comes from the
# PyG wheel page. These URLs are the ones the original installs used.
#
# --index-strategy unsafe-best-match is needed because the PyTorch index also lists
# common packages such as numpy, at other versions. Under uv's default strategy the
# first index naming a package wins, and the pins would then fail.
case "$ENV_NAME" in
  .venv)     PY=3.12.3
             OPTS=(--index-strategy unsafe-best-match
                   --extra-index-url https://download.pytorch.org/whl/cu130) ;;
  .venv_kg)  PY=3.13.17
             OPTS=(--index-strategy unsafe-best-match
                   --extra-index-url https://download.pytorch.org/whl/cu128) ;;
  .venv_msp) PY=3.13.17
             OPTS=(--index-strategy unsafe-best-match
                   --extra-index-url https://download.pytorch.org/whl/cu128
                   --find-links https://data.pyg.org/whl/torch-2.11.0+cu128.html) ;;
  *) echo "unknown environment: $ENV_NAME" >&2; exit 2 ;;
esac
