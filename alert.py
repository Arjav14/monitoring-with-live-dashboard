import logging

class Alert:
    def __init__(self):
        logging.basicConfig(level=logging.INFO)
    
    def send(self, message):
        """Simple console alert"""
        logging.warning(f"⚠️ {message}")