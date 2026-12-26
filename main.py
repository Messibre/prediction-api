"""Entry point for Render: `uvicorn main:app`. Everything is in the gezana_api package."""

import logging

from gezana_api.app import create_app

logging.basicConfig(level=logging.INFO)
app = create_app()
