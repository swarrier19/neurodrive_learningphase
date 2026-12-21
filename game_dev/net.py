import socket, threading, queue, json, time

class Net:
    def __init__(self, host="127.0.0.1", port=5000):
        self.inbox, self.outbox = queue.Queue(), queue.Queue()
        self.connected, self.rtts = False, []
        threading.Thread(target=self._receive, args=(host, port), daemon=True).start()

    def send(self, msg):
        if self.connected:
            self.outbox.put(msg)

    def _receive(self, host, port):
        try:
            sock = socket.create_connection((host, port), timeout=3)
            sock.settimeout(None)
            self.connected = True
            threading.Thread(target=self._send, args=(sock,), daemon=True).start()
            threading.Thread(target=self._ping, daemon=True).start()
            for line in sock.makefile("r"):
                msg = json.loads(line)
                if msg["type"] == "ping":
                    self.rtts.append((time.perf_counter() - msg["t"]) * 1000)
                    if len(self.rtts) % 10 == 0:
                        print(f"Average RTT: {sum(self.rtts)/len(self.rtts):.2f} ms")
                else:
                    self.inbox.put(msg)
        except (OSError, ValueError) as e:
            print("Network error:", e)
        finally:
            self.connected = False

    def _send(self, sock):
        try:
            while True:
                sock.sendall((json.dumps(self.outbox.get()) + "\n").encode())
        except OSError:
            self.connected = False

    def _ping(self):
        while self.connected:
            self.send({"type": "ping", "t": time.perf_counter()})
            time.sleep(1)