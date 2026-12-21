import socket, threading, queue, json

clients, lock = {}, threading.Lock()

def broadcast(msg, sender):
    with lock:
        for cid, q in clients.items():
            if cid != sender:
                q.put(msg)

def writer(conn, q):
    try:
        while (msg := q.get()) is not None:
            conn.sendall((json.dumps(msg) + "\n").encode())
    except OSError:
        pass

def handle(conn, cid):
    q = queue.Queue()
    with lock:
        clients[cid] = q
    threading.Thread(target=writer, args=(conn, q), daemon=True).start()
    print(f"Client {cid} connected")
    try:
        for line in conn.makefile("r"):
            msg = json.loads(line)
            if msg["type"] == "ping":
                q.put(msg)
            else:
                msg["id"] = cid
                broadcast(msg, cid)
    except (OSError, ValueError):
        pass
    finally:
        with lock:
            del clients[cid]
        q.put(None)
        broadcast({"type": "left", "id": cid}, cid)
        conn.close()
        print(f"Client {cid} disconnected")

server = socket.create_server(("127.0.0.1", 5000))
server.settimeout(1)
print("Server running")
cid = 0
while True:
    try:
        conn, _ = server.accept()
    except socket.timeout:
        continue
    cid += 1
    threading.Thread(target=handle, args=(conn, cid), daemon=True).start()