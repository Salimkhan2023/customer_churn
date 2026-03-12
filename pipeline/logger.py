
from __future__ import annotations
import logging, logging.handlers, os, sys, json
from datetime import datetime

class JsonFormatter(logging.Formatter):
    def __init__(self, run_id: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.run_id = run_id
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.utcfromtimestamp(record.created).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "level": record.levelname,
            "logger": record.name,
            "run_id": self.run_id,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)

def get_logger(name: str, log_dir: str = "logs", level: int = logging.INFO, run_id: str | None = None) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    logger.propagate = False
    rid = run_id or datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    text_fmt = logging.Formatter(
        fmt=f"%(asctime)s | %(levelname)s | %(name)s | run_id={rid} | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    sh = logging.StreamHandler(sys.stdout); sh.setLevel(level); sh.setFormatter(text_fmt); logger.addHandler(sh)
    fh = logging.handlers.RotatingFileHandler(os.path.join(log_dir, "app.log"), maxBytes=5*1024*1024, backupCount=5, encoding="utf-8")
    fh.setLevel(level); fh.setFormatter(text_fmt); logger.addHandler(fh)
    jh = logging.handlers.RotatingFileHandler(os.path.join(log_dir, "app.jsonl"), maxBytes=5*1024*1024, backupCount=5, encoding="utf-8")
    jh.setLevel(level); jh.setFormatter(JsonFormatter(run_id=rid)); logger.addHandler(jh)
    return logger
