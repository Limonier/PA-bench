"""Model HTTPS transport restricted to the Tailscale overlay."""
import http.client
import ipaddress
import socket
import subprocess

TAIL4=ipaddress.ip_network("100.64.0.0/10")
TAIL6=ipaddress.ip_network("fd7a:115c:a1e0::/48")
# Verified private HTTPS ingress for both model hosts, 2026-12-06.
# The TLS hostname/SNI remains the requested domain; never disable verification.
PINNED={
    "cqhbod8bjjjbcoakk8pmeebgkaq9akcq.openapi-sj.sii.edu.cn":"fd7a:115c:a1e0:b1a:0:1:afc:fc1b",
    "8bjahbmodog5ce5kj99k8koqm9hcg9kc.openapi-sj.sii.edu.cn":"fd7a:115c:a1e0:b1a:0:1:afc:fc1b",
}


class TailnetUnavailable(OSError):
    pass


def is_tailnet(value):
    try:ip=ipaddress.ip_address(value)
    except ValueError:return False
    return ip in (TAIL4 if ip.version==4 else TAIL6)


def local_tailnet_ip(version):
    try:
        out=subprocess.check_output(["tailscale","ip",f"-{version}"],timeout=8,stderr=subprocess.DEVNULL,
                                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        value=out.decode("ascii").strip().splitlines()[0]
    except (OSError,subprocess.SubprocessError,UnicodeError,IndexError) as exc:
        raise TailnetUnavailable("cannot determine local Tailscale source address") from exc
    if not is_tailnet(value) or ipaddress.ip_address(value).version!=version:
        raise TailnetUnavailable("local Tailscale source is missing or invalid")
    return value


def tailnet_socket(address,timeout=None,source_address=None):
    host,port=address
    if host not in PINNED:
        raise TailnetUnavailable("model host is not in the approved Tailscale endpoint set")
    attempted=set();last=None
    def connect(value):
        nonlocal last
        if not is_tailnet(value) or value in attempted:return None
        attempted.add(value)
        try:
            source=local_tailnet_ip(ipaddress.ip_address(value).version)
            return socket.create_connection((value,port),timeout,source_address=(source,0))
        except OSError as exc:
            last=exc
            return None
    # Private ingress avoids the unreliable split-DNS lookup on the hot path.
    sock=connect(PINNED[host])
    if sock is not None:return sock
    # An ingress may change. Re-resolve, but never accept a public destination.
    try:
        values=[v[4][0] for v in socket.getaddrinfo(host,port,type=socket.SOCK_STREAM)]
    except OSError as exc:
        last=exc;values=[]
    for value in values:
        sock=connect(value)
        if sock is not None:return sock
    raise TailnetUnavailable("no reachable Tailscale-only model connection") from last


class TailscaleHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self,host,**kwargs):
        super().__init__(host,**kwargs)
        self._create_connection=tailnet_socket
