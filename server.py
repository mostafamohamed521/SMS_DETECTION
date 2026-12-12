"""Local SpamGuard server. Loads the existing model without retraining."""
import argparse, json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from nlp.predict import SpamPredictor
WEB = Path(__file__).resolve().parent / 'web'
class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)
    def send_json(self, status, payload):
        raw = json.dumps(payload).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_POST(self):
        if self.path != '/api/predict':
            return self.send_json(404, {'error':'Endpoint not found.'})
        try:
            length = int(self.headers.get('Content-Length','0'))
            if not 0 < length <= 8192:
                return self.send_json(400, {'error':'Invalid request size.'})
            if self.headers.get_content_type() != 'application/json':
                return self.send_json(415, {'error':'Expected JSON.'})
            data = json.loads(self.rfile.read(length))
            message = data.get('message') if isinstance(data,dict) else None
            if not isinstance(message,str) or not message.strip() or len(message.encode('utf-16-le'))//2 > 500:
                return self.send_json(400, {'error':'Enter a message between 1 and 500 characters.'})
            prediction = self.server.predictor.predict(message.strip())
        except (ValueError, UnicodeError):
            return self.send_json(400, {'error':'Invalid request.'})
        except Exception:
            return self.send_json(500, {'error':'Model could not analyze the message.'})
        self.send_json(200,prediction)
if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8000)
    args=parser.parse_args()
    predictor=SpamPredictor()
    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as server:
        server.predictor=predictor
        print(f'SpamGuard is running at http://127.0.0.1:{args.port}',flush=True)
        try: server.serve_forever()
        except KeyboardInterrupt: pass
