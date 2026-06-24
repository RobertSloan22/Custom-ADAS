"""Flask MJPEG streaming server.

Serves the annotated ADAS video feed over HTTP so it can be viewed from any
browser on the network (phone, tablet, laptop) instead of a monitor wired to
the Jetson.
"""

import cv2
from flask import Flask, Response, render_template

from .config import Config
from .pipeline import ADASPipeline


def create_app(pipeline: ADASPipeline) -> Flask:
    app = Flask(__name__)
    cfg = pipeline.config
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), cfg.jpeg_quality]

    def mjpeg_stream():
        for frame in pipeline.frames():
            ok, buffer = cv2.imencode(".jpg", frame, encode_params)
            if not ok:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/video_feed")
    def video_feed():
        return Response(
            mjpeg_stream(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    return app


def run_server(config: Config) -> None:
    """Build the pipeline and start the streaming server (blocking)."""
    pipeline = ADASPipeline(config)
    app = create_app(pipeline)
    # threaded=True lets the browser fetch the page while the feed streams.
    app.run(host=config.web_host, port=config.web_port, threaded=True, debug=False)
