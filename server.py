#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

import argparse,os,re,logging,sqlite3,base64
import asyncio
import sys
import pandas as pd
from contextlib import asynccontextmanager
from typing import Dict
from datetime import datetime
import uvicorn
from agent_tools import run_bot2
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, Request,WebSocket
from fastapi.responses import FileResponse,JSONResponse,Response
from loguru import logger
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone


from pipecat.transports.network.webrtc_connection import IceServer, SmallWebRTCConnection

# Load environment variables
load_dotenv(override=True)

app = FastAPI()

api_key = os.getenv("PINECONE_API_KEY")
environment = "us-east-1"
index_name = "indigo-faq-pipecat"

pc = Pinecone(api_key=api_key)
index = pc.Index(index_name)

# Embedding model
model = SentenceTransformer("intfloat/e5-base")

FLIGHT_DATA = pd.read_csv("flight_status_data.csv")

# Store connections by pc_id
pcs_map: Dict[str, SmallWebRTCConnection] = {}

# XIRSYS_USERNAME = os.getenv("XIRSYS_USERNAME")
# XIRSYS_CREDENTIAL = os.getenv("XIRSYS_CREDENTIAL")

# # Configure ICE servers using your Xirsys credentials
# ice_servers = [
#     # STUN server from Xirsys
#     IceServer(
#         urls="stun:bn-turn1.xirsys.com",
#     ),
#     # TURN servers from Xirsys (UDP, TCP, TLS over TCP)
#     # The pipecat IceServer class expects a single URL string for 'urls'.
#     # So, we'll create separate IceServer objects for each distinct URL you want to use.
#     # It's good to include UDP, TCP, and TLS options for maximum compatibility.

#     # UDP TURN servers
#     IceServer(
#         urls="turn:bn-turn1.xirsys.com:80?transport=udp",
#         username=XIRSYS_USERNAME,
#         credential=XIRSYS_CREDENTIAL,
#     ),
#     IceServer(
#         urls="turn:bn-turn1.xirsys.com:3478?transport=udp",
#         username=XIRSYS_USERNAME,
#         credential=XIRSYS_CREDENTIAL,
#     ),
#     # TCP TURN servers
#     IceServer(
#         urls="turn:bn-turn1.xirsys.com:80?transport=tcp",
#         username=XIRSYS_USERNAME,
#         credential=XIRSYS_CREDENTIAL,
#     ),
#     IceServer(
#         urls="turn:bn-turn1.xirsys.com:3478?transport=tcp",
#         username=XIRSYS_USERNAME,
#         credential=XIRSYS_CREDENTIAL,
#     ),
#     # TLS over TCP TURN servers (often the most reliable for strict firewalls)
#     IceServer(
#         urls="turns:bn-turn1.xirsys.com:443?transport=tcp",
#         username=XIRSYS_USERNAME,
#         credential=XIRSYS_CREDENTIAL,
#     ),
#     IceServer(
#         urls="turns:bn-turn1.xirsys.com:5349?transport=tcp",
#         username=XIRSYS_USERNAME,
#         credential=XIRSYS_CREDENTIAL,
#     ),
# ]

ice_servers = [
    IceServer(
        urls="stun:localhost:3479"
    ),
    IceServer(
        urls="turn:localhost:3479?transport=udp",
        username="test",
        credential="test123"
    ),
    IceServer(
        urls="turn:localhost:3479?transport=tcp",
        username="test",
        credential="test123"
    )
]

@app.post("/api/offer")
async def offer(request: dict, background_tasks: BackgroundTasks):
    pc_id = request.get("pc_id")

    if pc_id and pc_id in pcs_map:
        pipecat_connection = pcs_map[pc_id]
        logger.info(f"Reusing existing connection for pc_id: {pc_id}")
        await pipecat_connection.renegotiate(sdp=request["sdp"], type=request["type"])
    else:
        pipecat_connection = SmallWebRTCConnection(ice_servers)
        await pipecat_connection.initialize(sdp=request["sdp"], type=request["type"])

        @pipecat_connection.event_handler("closed")
        async def handle_disconnected(webrtc_connection: SmallWebRTCConnection):
            logger.info(f"Discarding peer connection for pc_id: {webrtc_connection.pc_id}")
            pcs_map.pop(webrtc_connection.pc_id, None)

        background_tasks.add_task(run_bot2, pipecat_connection)

    answer = pipecat_connection.get_answer()
    # Updating the peer connection inside the map
    pcs_map[answer["pc_id"]] = pipecat_connection

    return answer


@app.get("/")
async def serve_index():
    return FileResponse("index.html")


    
@asynccontextmanager
async def lifespan(app: FastAPI):
    yield  # Run app
    coros = [pc.disconnect() for pc in pcs_map.values()]
    await asyncio.gather(*coros)
    pcs_map.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WebRTC demo")
    parser.add_argument(
        "--host", default="localhost", help="Host for HTTP server (default: localhost)"
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="Port for HTTP server (default: 8000)"
    )
    parser.add_argument("--verbose", "-v", action="count")
    args = parser.parse_args()

    logger.remove(0)
    if args.verbose:
        logger.add(sys.stderr, level="TRACE")
    else:
        logger.add(sys.stderr, level="DEBUG")

    uvicorn.run(app, host=args.host, port=args.port)
