from main.client import MODELS
import socket,ssl
for role in ("events","answer"):
    host=MODELS[role][1]+".openapi-sj.sii.edu.cn"
    try:
        with socket.create_connection((host,443),timeout=8) as sock,ssl.create_default_context().wrap_socket(sock,server_hostname=host) as tls:
            print(role,tls.version())
    except OSError as e: print(role,type(e).__name__,str(e))
