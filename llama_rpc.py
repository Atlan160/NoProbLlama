"""Rechenarbeit per RPC auf einen anderen PC im Heimnetz verteilen.

Der PC, der mitrechnet, startet ggml-rpc-server aus seinem llama.cpp-Ordner und stellt damit seine GPU bereit. Der PC mit dem Modell
startet llama-server mit --rpc <adresse>:<port>; llama.cpp verteilt die Layer dann auch auf diese GPU und schickt die Gewichte beim
Laden über das Netz. Beide brauchen dieselbe llama.cpp-Version, sonst lehnt der Server die Verbindung ab.

Damit sich die PCs finden, antwortet ein freigebender PC auf eine Rundsendung im Netz (UDP) mit Name, Adresse, GPU und Version.
ggml-rpc-server hat keine Anmeldung: Wer ihn erreicht, kann darauf rechnen und Speicher belegen. Deshalb lauscht er nur auf der
gewählten Adresse im Heimnetz und nie auf allen Netzwerken."""
import ipaddress
import json
import socket
import subprocess
import threading
import time
from pathlib import Path

DEFAULT_PORT = 50052
DISCOVERY_PORT = 50053
SERVER_EXES = ("ggml-rpc-server.exe", "rpc-server.exe")  # Neuere Pakete nennen ihn ggml-rpc-server, ältere rpc-server.
QUESTION = b"NoProbLlama-RPC?"
CACHE_DIR = Path.home() / "AppData" / "Local" / "llama.cpp" / "rpc"  # Hier legt ggml-rpc-server mit -c die übertragenen Gewichte ab.


def server_exe(llama_dir):
    """Der RPC-Server im llama.cpp-Ordner, None wenn das Paket keinen enthält."""
    for name in SERVER_EXES:
        path = Path(llama_dir) / name
        if path.is_file():
            return path
    return None


def _rank(address):
    """Heimnetze zuerst. 172.16/12 kommt zuletzt, dort liegen oft virtuelle Adapter von WSL und Hyper-V."""
    for rank, net in enumerate(("192.168.0.0/16", "10.0.0.0/8", "172.16.0.0/12")):
        if ipaddress.ip_address(address) in ipaddress.ip_network(net):
            return rank
    return 3


def lan_addresses():
    """Die privaten IPv4-Adressen dieses PCs, die wahrscheinlichste zuerst."""
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
    except OSError:
        infos = []
    found = []
    for info in infos:
        address = info[4][0]
        ip = ipaddress.ip_address(address)
        if ip.is_private and not ip.is_loopback and not ip.is_link_local and address not in found:
            found.append(address)
    return sorted(found, key=_rank)


def parse_servers(text):
    """Zerlegt "a:1, b" in ["a:1", "b:50052"]. Leere Einträge fallen weg, ein fehlender Port wird ergänzt."""
    servers = []
    for part in str(text).replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        host, _, port = part.rpartition(":") if ":" in part else (part, "", "")
        servers.append(f"{host}:{port or DEFAULT_PORT}")
    return servers


def split_server(entry):
    """ "192.168.1.20:50052" -> ("192.168.1.20", 50052). Ungültige Ports ergeben ValueError."""
    host, _, port = entry.rpartition(":")
    port = int(port)
    if not host or not 0 < port < 65536:
        raise ValueError(entry)
    return host, port


def check(entry, timeout=3.0):
    """Ob der RPC-Server erreichbar ist. Liefert None bei Erfolg, sonst die Fehlermeldung."""
    try:
        host, port = split_server(entry)
        with socket.create_connection((host, port), timeout=timeout):
            return None
    except ValueError:
        return f"ungültige Adresse: {entry}"
    except OSError as err:
        return str(err)


def start_server(exe, host, port, cache):
    """Startet ggml-rpc-server ohne eigenes Fenster. Die Ausgabe kommt über stdout, für das Log der App."""
    args = [str(exe), "-H", host, "-p", str(port)]
    if cache:
        args.append("-c")
    return subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", bufsize=1, cwd=str(Path(exe).parent), creationflags=subprocess.CREATE_NO_WINDOW)


def stop_server(proc):
    """Beendet nur den eigenen Server-Prozess."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        proc.kill()


def cache_size():
    """Belegter Platz des RPC-Caches auf diesem PC in Bytes."""
    if not CACHE_DIR.is_dir():
        return 0
    return sum(path.stat().st_size for path in CACHE_DIR.rglob("*") if path.is_file())


class Responder:
    """Beantwortet Suchanfragen anderer NoProbLlama-Fenster, solange dieser PC freigegeben ist."""

    def __init__(self, info):
        self.info = info  # name, host, port, build, gpu
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("", DISCOVERY_PORT))
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        while True:
            try:
                data, sender = self.sock.recvfrom(256)
            except OSError:
                return  # Socket geschlossen.
            if data == QUESTION:
                try:
                    self.sock.sendto(json.dumps(self.info).encode("utf-8"), sender)
                except OSError:
                    pass

    def close(self):
        self.sock.close()


def _broadcast_targets():
    """255.255.255.255 erreicht unter Windows oft nur einen Adapter, deshalb zusätzlich das /24-Netz jeder eigenen Adresse."""
    targets = ["255.255.255.255"]
    for address in lan_addresses():
        targets.append(str(ipaddress.ip_network(f"{address}/24", strict=False).broadcast_address))
    return list(dict.fromkeys(targets))


def discover(seconds=2.0):
    """Sucht freigegebene PCs im Netz. Liefert eine Liste von Antworten (dict mit name, host, port, build, gpu)."""
    own = set(lan_addresses())
    found = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.settimeout(0.3)
        for target in _broadcast_targets():
            try:
                sock.sendto(QUESTION, (target, DISCOVERY_PORT))
            except OSError:
                pass
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                data, sender = sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                info = json.loads(data.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                continue
            if not isinstance(info, dict):
                continue
            info["host"] = str(info.get("host") or sender[0])
            info["own"] = info["host"] in own
            found[f"{info['host']}:{info.get('port', DEFAULT_PORT)}"] = info
    return list(found.values())
