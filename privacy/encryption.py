"""TLS transport security for the Flower gRPC channel (Phase 5.1).

* :func:`generate_tls_materials` creates a private CA plus a CA-signed server certificate (RSA, SHA-256, SANs) and
  writes ``ca.crt`` / ``server.crt`` / ``server.key`` to ``privacy/certs/`` (git-ignored). The CA *private key is
  discarded by default*: nobody can mint further certificates from the files on disk; rotate by regenerating.
* :func:`load_server_credentials` -> ``(ca_cert, server_cert, server_key)`` bytes, the exact tuple accepted by
  ``flwr.server.start_server(certificates=...)`` / ``python -m federated.server --certificates``.
* :func:`load_client_root_certificates` -> CA bytes for ``flwr.client.start_client(root_certificates=...)``.
* :func:`validate_tls_materials` -> structured pass/fail checks (chain, validity window, SAN, key match, ...).
* :func:`grpc_tls_handshake_check` performs a REAL gRPC TLS handshake on an ephemeral loopback port (the same
  grpcio stack Flower uses) and proves that plaintext / wrong-CA clients are rejected.

Self-signed certificates give channel confidentiality + server authentication for a controlled consortium. They do
NOT provide client authentication (mTLS) - see the report's "limitations" section.
"""
from __future__ import annotations

import datetime as dt
import ipaddress
import logging
import os
import stat
from concurrent import futures
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple, Union

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

import config

logger = logging.getLogger("fedguard.privacy.tls")
PathLike = Union[str, Path]


@dataclass(frozen=True)
class TLSPaths:
    ca_cert: Path
    server_cert: Path
    server_key: Path

    def as_tuple(self) -> Tuple[str, str, str]:
        return str(self.ca_cert), str(self.server_cert), str(self.server_key)


def tls_paths(certs_dir: Optional[PathLike] = None) -> TLSPaths:
    d = Path(certs_dir or config.CERTS_DIR)
    return TLSPaths(d / config.TLS_CA_CERT_NAME, d / config.TLS_SERVER_CERT_NAME, d / config.TLS_SERVER_KEY_NAME)


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
def _name(cn: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.ORGANIZATION_NAME, "FedGuard AI"),
                      x509.NameAttribute(NameOID.COMMON_NAME, cn)])


def _san_entries(hosts: Iterable[str]) -> list:
    out = []
    for h in hosts:
        try:
            out.append(x509.IPAddress(ipaddress.ip_address(h)))
        except ValueError:
            out.append(x509.DNSName(h))
    return out


def _new_key(key_bits: int):
    if key_bits <= 0:                      # convenience: key_bits=0 -> ECDSA P-256
        return ec.generate_private_key(ec.SECP256R1())
    return rsa.generate_private_key(public_exponent=65537, key_size=int(key_bits))


def _pem_key(key) -> bytes:
    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())


def _write(path: Path, data: bytes, private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if private:
        try:
            os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)           # 0600
        except OSError:                                           # pragma: no cover (non-POSIX)
            logger.warning("could not restrict permissions on %s", path)


def generate_tls_materials(certs_dir: Optional[PathLike] = None, *, hosts: Sequence[str] = config.TLS_SERVER_HOSTS,
                           valid_days: int = config.TLS_VALID_DAYS, key_bits: int = config.TLS_KEY_BITS,
                           overwrite: bool = False, keep_ca_key: bool = False, now: Optional[dt.datetime] = None) -> TLSPaths:
    """Create ``ca.crt``, ``server.crt``, ``server.key`` in ``certs_dir`` (default ``privacy/certs``).

    ``hosts`` become the server certificate's SubjectAltNames (DNS names or IPs) - gRPC verifies the target address
    against them, so include the address clients actually dial. ``keep_ca_key=True`` also writes ``ca.key``.
    """
    p = tls_paths(certs_dir)
    if not overwrite and all(f.exists() for f in (p.ca_cert, p.server_cert, p.server_key)):
        raise FileExistsError(f"TLS materials already exist in {p.ca_cert.parent} (pass overwrite=True to rotate)")
    if not hosts:
        raise ValueError("at least one host / IP is required for the server certificate SAN")
    now = (now or dt.datetime.now(dt.timezone.utc)).replace(microsecond=0)
    not_before = now - dt.timedelta(minutes=5)                    # tolerate small clock skew between orgs

    ca_key, srv_key = _new_key(key_bits), _new_key(key_bits)
    ca_name = _name("FedGuard AI Private CA")
    ca_cert = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name).public_key(ca_key.public_key())
               .serial_number(x509.random_serial_number()).not_valid_before(not_before)
               .not_valid_after(now + dt.timedelta(days=valid_days))
               .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
               .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True, content_commitment=False,
                                            key_encipherment=False, data_encipherment=False, key_agreement=False,
                                            encipher_only=False, decipher_only=False), critical=True)
               .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
               .sign(ca_key, hashes.SHA256()))
    srv_cert = (x509.CertificateBuilder().subject_name(_name(str(list(hosts)[0]))).issuer_name(ca_name)
                .public_key(srv_key.public_key()).serial_number(x509.random_serial_number()).not_valid_before(not_before)
                .not_valid_after(now + dt.timedelta(days=valid_days))
                .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                .add_extension(x509.SubjectAlternativeName(_san_entries(hosts)), critical=False)
                .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
                .add_extension(x509.KeyUsage(digital_signature=True, key_encipherment=isinstance(srv_key, rsa.RSAPrivateKey),
                                             content_commitment=False, data_encipherment=False, key_agreement=False,
                                             key_cert_sign=False, crl_sign=False, encipher_only=False, decipher_only=False),
                               critical=True)
                .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
                .add_extension(x509.SubjectKeyIdentifier.from_public_key(srv_key.public_key()), critical=False)
                .sign(ca_key, hashes.SHA256()))
    _write(p.ca_cert, ca_cert.public_bytes(serialization.Encoding.PEM))
    _write(p.server_cert, srv_cert.public_bytes(serialization.Encoding.PEM))
    _write(p.server_key, _pem_key(srv_key), private=True)
    if keep_ca_key:
        _write(p.ca_cert.parent / "ca.key", _pem_key(ca_key), private=True)
    logger.info("wrote TLS materials to %s (valid %d days, SAN=%s)", p.ca_cert.parent, valid_days, list(hosts))
    return p


# --------------------------------------------------------------------------- #
# Flower-compatible credentials
# --------------------------------------------------------------------------- #
def load_server_credentials(certs_dir: Optional[PathLike] = None) -> Tuple[bytes, bytes, bytes]:
    """``(ca_cert, server_cert, server_key)`` PEM bytes -> ``flwr.server.start_server(certificates=...)``."""
    p = tls_paths(certs_dir)
    missing = [str(f) for f in (p.ca_cert, p.server_cert, p.server_key) if not f.exists()]
    if missing:
        raise FileNotFoundError(f"missing TLS files {missing}; run `python -m privacy.encryption --generate`")
    return p.ca_cert.read_bytes(), p.server_cert.read_bytes(), p.server_key.read_bytes()


def load_client_root_certificates(certs_dir: Optional[PathLike] = None) -> bytes:
    """CA certificate PEM bytes -> ``flwr.client.start_client(root_certificates=...)``. Clients never need the key."""
    ca = tls_paths(certs_dir).ca_cert
    if not ca.exists():
        raise FileNotFoundError(f"missing {ca}; distribute ca.crt (public) to every client organisation")
    return ca.read_bytes()


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
@dataclass
class TLSValidationReport:
    ok: bool
    checks: Dict[str, bool] = field(default_factory=dict)
    details: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"ok": self.ok, "checks": dict(self.checks), "details": dict(self.details)}

    def failed(self) -> list:
        return [k for k, v in self.checks.items() if not v]


def _utc(t: dt.datetime) -> dt.datetime:
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def _not_before(c: x509.Certificate) -> dt.datetime:
    return _utc(getattr(c, "not_valid_before_utc", None) or c.not_valid_before)


def _not_after(c: x509.Certificate) -> dt.datetime:
    return _utc(getattr(c, "not_valid_after_utc", None) or c.not_valid_after)


def _pub_numbers(pub):
    return pub.public_numbers()


def validate_tls_materials(certs_dir: Optional[PathLike] = None, *, host: str = "localhost",
                           min_remaining_days: int = config.TLS_MIN_REMAINING_DAYS,
                           now: Optional[dt.datetime] = None) -> TLSValidationReport:
    """Structured certificate checks. Never raises for a bad certificate - returns ``ok=False`` + failing check names."""
    p = tls_paths(certs_dir)
    checks: Dict[str, bool] = {}
    details: Dict[str, object] = {}
    checks["files_exist"] = all(f.exists() for f in (p.ca_cert, p.server_cert, p.server_key))
    if not checks["files_exist"]:
        return TLSValidationReport(False, checks, {"missing": [str(f) for f in (p.ca_cert, p.server_cert, p.server_key) if not f.exists()]})
    now = _utc(now or dt.datetime.now(dt.timezone.utc))
    try:
        ca = x509.load_pem_x509_certificate(p.ca_cert.read_bytes())
        srv = x509.load_pem_x509_certificate(p.server_cert.read_bytes())
        key = serialization.load_pem_private_key(p.server_key.read_bytes(), password=None)
    except Exception as e:                                         # malformed PEM / encrypted key
        checks["parseable"] = False
        return TLSValidationReport(False, checks, {"error": f"{type(e).__name__}: {e}"})
    checks["parseable"] = True

    bc = ca.extensions.get_extension_for_class(x509.BasicConstraints).value
    checks["ca_is_ca"] = bool(bc.ca)
    try:
        srv.verify_directly_issued_by(ca)
        checks["server_signed_by_ca"] = True
    except Exception:
        checks["server_signed_by_ca"] = False
    checks["key_matches_certificate"] = _pub_numbers(key.public_key()) == _pub_numbers(srv.public_key())
    checks["ca_in_validity_window"] = _not_before(ca) <= now <= _not_after(ca)
    checks["server_in_validity_window"] = _not_before(srv) <= now <= _not_after(srv)
    remaining = min((_not_after(srv) - now).days, (_not_after(ca) - now).days)
    checks["not_expiring_soon"] = remaining >= min_remaining_days
    details.update(server_not_after=_not_after(srv).isoformat(), ca_not_after=_not_after(ca).isoformat(),
                   remaining_days=int(remaining), subject=srv.subject.rfc4514_string(), issuer=srv.issuer.rfc4514_string())

    try:
        san = srv.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        dns, ips = san.get_values_for_type(x509.DNSName), [str(i) for i in san.get_values_for_type(x509.IPAddress)]
    except x509.ExtensionNotFound:
        dns, ips = [], []
    details["san"] = {"dns": dns, "ip": ips}
    try:
        want = str(ipaddress.ip_address(host))
        checks["san_matches_host"] = want in ips
    except ValueError:
        checks["san_matches_host"] = host in dns
    try:
        eku = srv.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
        checks["server_auth_eku"] = ExtendedKeyUsageOID.SERVER_AUTH in eku
    except x509.ExtensionNotFound:
        checks["server_auth_eku"] = False
    if isinstance(key, rsa.RSAPrivateKey):
        checks["key_strength_ok"] = key.key_size >= 2048
        details["key"] = f"RSA-{key.key_size}"
    elif isinstance(key, ec.EllipticCurvePrivateKey):
        checks["key_strength_ok"] = key.curve.key_size >= 256
        details["key"] = f"EC-{key.curve.name}"
    else:                                                         # pragma: no cover
        checks["key_strength_ok"] = False
    sig_hash = srv.signature_hash_algorithm
    checks["sha2_signature"] = bool(sig_hash and sig_hash.name in ("sha256", "sha384", "sha512"))
    details["signature_hash"] = getattr(sig_hash, "name", None)
    if os.name == "posix":
        mode = stat.S_IMODE(p.server_key.stat().st_mode)
        checks["key_file_private"] = (mode & 0o077) == 0
        details["key_file_mode"] = oct(mode)
    return TLSValidationReport(all(checks.values()), checks, details)


def ensure_tls_materials(certs_dir: Optional[PathLike] = None, *, host: str = "localhost", **gen_kwargs) -> TLSPaths:
    """Return valid TLS paths, (re)generating the materials when missing, invalid or about to expire."""
    rep = validate_tls_materials(certs_dir, host=host)
    if rep.ok:
        return tls_paths(certs_dir)
    logger.warning("TLS materials missing/invalid (%s) - regenerating", rep.failed() or rep.details)
    return generate_tls_materials(certs_dir, overwrite=True, **gen_kwargs)


# --------------------------------------------------------------------------- #
# Live handshake (grpcio is a hard dependency of flwr)
# --------------------------------------------------------------------------- #
def grpc_tls_handshake_check(certs_dir: Optional[PathLike] = None, *, host: str = "localhost", timeout: float = 10.0) -> Dict[str, bool]:
    """Real TLS handshakes against an ephemeral gRPC server on the loopback interface.

    Returns ``{"tls_roundtrip": ..., "plaintext_client_rejected": ..., "untrusted_ca_rejected": ...}``; all must be True.
    """
    import grpc

    ca, cert, key = load_server_credentials(certs_dir)
    handler = grpc.method_handlers_generic_handler(
        "fedguard.Ping", {"Echo": grpc.unary_unary_rpc_method_handler(lambda req, ctx: req, request_deserializer=None,
                                                                     response_serializer=None)})
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    server.add_generic_rpc_handlers((handler,))
    port = server.add_secure_port("127.0.0.1:0", grpc.ssl_server_credentials(((key, cert),)))
    server.start()
    target = f"{host}:{port}"

    def call(channel) -> bool:
        try:
            return channel.unary_unary("/fedguard.Ping/Echo")(b"fedguard", timeout=timeout) == b"fedguard"
        except grpc.RpcError:
            return False
        finally:
            channel.close()

    try:
        # a throw-away unrelated CA the server was NOT signed by
        import tempfile
        with tempfile.TemporaryDirectory() as other:
            other_ca = generate_tls_materials(other, key_bits=2048).ca_cert.read_bytes()
        return {
            "tls_roundtrip": call(grpc.secure_channel(target, grpc.ssl_channel_credentials(root_certificates=ca))),
            "plaintext_client_rejected": not call(grpc.insecure_channel(target)),
            "untrusted_ca_rejected": not call(grpc.secure_channel(target, grpc.ssl_channel_credentials(root_certificates=other_ca))),
        }
    finally:
        server.stop(0)


def main(argv: Optional[Sequence[str]] = None) -> None:
    import argparse
    import json
    ap = argparse.ArgumentParser(description="FedGuard TLS helper")
    ap.add_argument("--certs-dir", default=str(config.CERTS_DIR))
    ap.add_argument("--generate", action="store_true", help="(re)generate ca.crt / server.crt / server.key")
    ap.add_argument("--host", action="append", help="extra SAN host/IP (repeatable); defaults + these")
    ap.add_argument("--days", type=int, default=config.TLS_VALID_DAYS)
    ap.add_argument("--keep-ca-key", action="store_true")
    ap.add_argument("--check", action="store_true", help="validate the existing materials and exit non-zero on failure")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if a.generate:
        hosts = list(dict.fromkeys(list(config.TLS_SERVER_HOSTS) + (a.host or [])))
        generate_tls_materials(a.certs_dir, hosts=hosts, valid_days=a.days, overwrite=True, keep_ca_key=a.keep_ca_key)
    rep = validate_tls_materials(a.certs_dir)
    print(json.dumps(rep.to_dict(), indent=2))
    if a.check and not rep.ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
