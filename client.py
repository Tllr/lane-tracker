import json
import socket
import threading
import time
from typing import Optional

HOST = "robot.local"   # or the Pi IP
PORT = 5000

sock_lock = threading.Lock()
current_sock: Optional[socket.socket] = None

pingTimeout = 0.5
last_ping = time.time()

ping = 0


STATE = dict({})

def get_state() -> dict:
    with sock_lock:
        return STATE

def get_sock() -> socket.socket:
    with sock_lock:
        return current_sock


def send_json(sock: socket.socket, message: dict) -> None:
    data = (json.dumps(message) + "\n").encode("utf-8")
    sock.sendall(data)


def receiver_loop(sock: socket.socket) -> None:
    """
    Receives newline-delimited JSON from backend until connection dies.
    """
    global current_sock
    global STATE
    global last_ping
    global pingTimeout
    buffer = ""

    try:
        while True:
            data = sock.recv(4096)
            if not data:
                raise ConnectionError("server closed connection")

            buffer += data.decode("utf-8")

            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()
                if not line:
                    continue

                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    print("Bad JSON:", line)
                    continue

                STATE = msg
                with sock_lock:
                    if msg["type"] == "state" and time.time() - last_ping > pingTimeout:
                        send = {"type": "command", "cmd": "mark_vision_connected", "value": True}
                        send_json(sock, send)
                        last_ping = time.time()

    except Exception as e:
        print("[RECV] disconnected:", e)

    finally:
        with sock_lock:
            if current_sock is sock:
                current_sock = None
        try:
            sock.close()
        except OSError:
            pass


def connection_manager() -> None:
    """
    Keeps trying to connect forever.
    Starts a receiver thread when connected.
    """
    global current_sock

    while True:
        with sock_lock:
            already_connected = current_sock is not None

        if already_connected:
            time.sleep(1.0)
            continue

        try:
            print(f"[CONNECTING] {HOST}:{PORT}")
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(5.0)
            sock.connect((HOST, PORT))
            sock.settimeout(None)

            with sock_lock:
                current_sock = sock

            print("[CONNECTED]")
            threading.Thread(target=receiver_loop, args=(sock,), daemon=True).start()

        except OSError as e:
            print("[CONNECT FAIL]", e)
            time.sleep(2.0)


def command_loop() -> None:
    """
    Lets you type commands and send them whenever connected.
    """
    global current_sock

    while True:
        text = input("cmd> ").strip()

        if text == "auto":
            msg = {"type": "command", "cmd": "set_mode", "value": "AUTO"}
        elif text == "manual":
            msg = {"type": "command", "cmd": "set_mode", "value": "MANUAL"}
        elif text.startswith("speed "):
            value = float(text.split()[1])
            msg = {"type": "command", "cmd": "set_speed", "value": value}
        elif text.startswith("steer "):
            value = float(text.split()[1])
            msg = {"type": "command", "cmd": "set_steering", "value": value}
        elif text == "ping":
            value = None
            msg = {"type": "command", "cmd": "ping", "value": value}
            send_json(current_sock, msg)
            ping = time.time()
            data = current_sock.recv(1024).decode("utf")
            print("ping time: ", time.time() - ping)
            continue
        elif text == "mark_vision_connected":
            msg = {"type": "command", "cmd": "mark_vision_connected", "value": True}

        else:
            if text == "get_state":
                print(get_state())
            print("Commands: auto, manual, speed <v>, steer <v>")
            continue

        with sock_lock:
            sock = current_sock

        if sock is None:
            print("Not connected")
            continue

        try:
            send_json(sock, msg)
        except OSError as e:
            print("[SEND FAIL]", e)

        time.sleep(0.05)



def connect_to_pi():
    threading.Thread(target=connection_manager, daemon=True).start()




# if __name__ == "__main__":
#     main()


