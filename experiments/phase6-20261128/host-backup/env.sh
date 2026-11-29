# Source this from bash/zsh before building.
export PATH="/Users/shivam/esp/phantom-hardware/tools-venv/bin:$PATH"
export SSL_CERT_FILE="$(/Users/shivam/esp/phantom-hardware/tools-venv/bin/python -m certifi)"
export REQUESTS_CA_BUNDLE="$SSL_CERT_FILE"
export IDF_PYTHON_ENV_PATH=/Users/shivam/.espressif/python_env/idf5.4_py3.10_env
source /Users/shivam/esp/phantom-hardware/esp-idf/export.sh
