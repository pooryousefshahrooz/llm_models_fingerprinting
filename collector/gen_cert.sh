#!/bin/bash
# Generates a self-signed TLS certificate/key pair used by the inference
# server, so captured traffic is genuine TLS-encrypted HTTPS rather than
# plaintext HTTP. Run once; re-run to rotate the cert.
set -e

CERT_DIR="$(cd "$(dirname "$0")/.." && pwd)/certs"
mkdir -p "$CERT_DIR"

openssl req -x509 -newkey rsa:2048 -nodes \
    -keyout "$CERT_DIR/server.key" \
    -out "$CERT_DIR/server.crt" \
    -days 365 \
    -subj "/CN=llm-inference-server"

echo "Wrote $CERT_DIR/server.key and $CERT_DIR/server.crt"
