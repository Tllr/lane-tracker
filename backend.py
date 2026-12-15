import json
import socket
import threading
import time
from typing import Dict, Any, Set, Tuple
import serial

HOST = "0.0.0.0"   # listen on all Pi interfaces
PORT = 5000
BAUD = 115200

ArduinoConnected = False
lastArduino = 0
maxArduinoWait = 0.3


VisionConnected = False
VisionAddress = None

# Shared robot state
robot_state: Dict[str, Any] = {
    "type": "state",
    "mode": "AUTO",
    "speed_desired": 0.0,
    "speed_actual": 0.0,
    "steering_desired": 0.0,
    "steering_actual": 0.0,
    "lane_error": 0.0,
    "fps": 0.0,
    "arduino_connected": False,
    "vision_connected": False,
    "timestamp": time.time(),
}

# Connected client sockets
clients: Set[socket.socket] = set()
clients_lock = threading.Lock()

state_lock = threading.Lock()

ser = serial.Serial("/dev/serial0", baudrate=BAUD, timeout=1)

def check_arduino_connection() -> bool:
    with state_lock:
        robot_state["arduino_connected"] = time.time() - lastArduino <= maxArduinoWait


def parse_arduino_message(msg: str) -> None:
    try:
        with state_lock:
            if "mark_arduino_connected" in msg:
                robot_state["arduino_connected"] = True
            if "speed_actual:" in msg:

                    robot_state["speed_actual"] = float(msg.partition("speed_actual:")[2].partition(",")[0])


            if "steering_actual:" in msg:
                robot_state["steering_actual"] = float(msg.partition("steering_actual:")[2].partition(",")[0])
    except ValueError:
        print("Bad arduino msg", flush=True)

def share_data_to_arduino(ser: serial.Serial):
    global lastArduino

    buffer = ""
    while True:
        with state_lock:
            snapshot = dict(robot_state)

        speed = snapshot["speed_desired"]
        steering = snapshot["steering_desired"]


        ser.write(f"T:{speed:.3f},S:{steering}\n".encode())

        waiting = ser.in_waiting
        if waiting > 0:
            buffer += ser.read(waiting).decode("utf-8", errors="ignore")

            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()
                if line:
                    lastArduino = time.time()
                    parse_arduino_message(line)


        check_arduino_connection()
        time.sleep(0.02) # 50Hz updates




def send_json(sock: socket.socket, message: Dict[str, Any]) -> None:
    """
    Send one newline-delimited JSON message.
    """
    data = (json.dumps(message) + "\n").encode("utf-8")
    sock.sendall(data)


def broadcast_state() -> None:
    """
    Send the latest robot state to all connected clients.
    Remove dead clients if send fails.
    """
    global ArduinoConnected
    global VisionConnected
    with state_lock:
        robot_state["timestamp"] = time.time()
        snapshot = dict(robot_state)


    if snapshot["arduino_connected"] and not ArduinoConnected:
        print(f"Arduino Connected at {snapshot['timestamp']}", flush=True)
        ArduinoConnected = True
    if snapshot["vision_connected"] and not VisionConnected:
        print(f"Vision Connected at {snapshot['timestamp']}", flush=True)
        VisionConnected = True
    dead_clients = []

    with clients_lock:
        for sock in list(clients):
            try:
                send_json(sock, snapshot)
            except OSError:
                dead_clients.append(sock)

        for sock in dead_clients:
            clients.discard(sock)
            try:
                sock.close()
            except OSError:
                pass


def handle_command(msg: Dict[str, Any], addr: Tuple[str, int]) -> None:
    """
    Process one client command.
    Replace this with your real robot logic.
    """
    global VisionAddress
    if msg.get("type") != "command":
        return

    cmd = msg.get("cmd")
    value = msg.get("value")

    with state_lock:
        if cmd == "set_mode" and isinstance(value, str):
            robot_state["mode"] = value
        elif cmd == "set_speed":
            robot_state["speed_desired"] = float(value)
        elif cmd == "set_steering":
            robot_state["steering_desired"] = float(value)
        elif cmd == "set_lane_error":
            robot_state["lane_error"] = float(value)
        elif cmd == "set_fps":
            robot_state["fps"] = float(value)
        elif cmd == "mark_vision_connected":
            robot_state["vision_connected"] = bool(value)
            VisionAddress  = addr
        elif cmd == "ping":

            if len(clients) > 0:
                try:
                    ping = {"type": "ping", "Value": 1}
                    for client in clients:
                        send_json(client, ping)
                except ConnectionRefusedError:
                    pass

        robot_state["timestamp"] = time.time()

    print(f"[CMD] from {addr}: {msg}")


def client_thread(conn: socket.socket, addr: Tuple[str, int]) -> None:
    """
    One thread per client.
    Reads newline-delimited JSON messages until disconnect.
    """
    global VisionAddress
    global VisionConnected
    print(f"[CONNECT] {addr}")

    with clients_lock:
        clients.add(conn)

    buffer = ""

    try:
        while True:
            data = conn.recv(4096)
            if not data:
                # clean disconnect
                break

            buffer += data.decode("utf-8")

            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                line = line.strip()
                if not line:
                    continue

                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    print(f"[WARN] bad JSON from {addr}: {line!r}")
                    continue

                handle_command(msg, addr)

    except ConnectionResetError:
        print(f"[DISCONNECT] reset by peer: {addr}")
        if addr == VisionAddress:
            robot_state["vision_connected"] = False
            print("Vision Disconnected", flush=True)
            VisionAddress = None
            VisionConnected = False
    except OSError as e:
        print(f"[DISCONNECT] socket error from {addr}: {e}")
        if addr == VisionAddress:
            robot_state["vision_connected"] = False
            VisionAddress = None
            VisionConnected = False
    finally:
        with clients_lock:
            clients.discard(conn)

        try:
            conn.close()
        except OSError:
            pass

        print(f"[CLOSED] {addr}")


def accept_loop(server: socket.socket) -> None:
    """
    Accept new clients forever.
    """
    while True:
        conn, addr = server.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        t = threading.Thread(target=client_thread, args=(conn, addr), daemon=True)
        t.start()




def broadcast_loop() -> None:
    """
    Push state to all clients at a fixed rate.
    """
    while True:
        broadcast_state()
        time.sleep(0.1)   # 10 Hz GUI/state broadcast

def failsafe() -> None:
    # zero speed and steering if peripherals arent connected
    while True:
        with state_lock:
            if not robot_state["vision_connected"] or not robot_state["arduino_connected"]:
                robot_state["speed_desired"] = 0.0
                robot_state["steering_desired"] = 0.0
                robot_state["timestamp"] = time.time()
        time.sleep(0.1)


def main() -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    # Lets you restart the server without waiting for the old port to time out
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

    server.bind((HOST, PORT))
    server.listen()
    print(f"[LISTENING] on {HOST}:{PORT}")

    threading.Thread(target=accept_loop, args=(server,), daemon=True).start()
    threading.Thread(target=broadcast_loop, daemon=True).start()
    threading.Thread(target=share_data_to_arduino, args=(ser,), daemon=True).start()
    threading.Thread(target=failsafe, daemon=True).start()

    # Keep main thread alive
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()