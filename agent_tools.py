#
# Copyright (c) 2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#
import os
import sys,aiohttp,asyncio

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.groq.stt import GroqSTTService
from pipecat.services.groq.tts import GroqTTSService
from pipecat.services.sarvam.tts import SarvamTTSService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService

from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.services.llm_service import FunctionCallParams
from pipecat.transcriptions.language import Language

from pipecat.services.piper.tts import PiperTTSService

load_dotenv(override=True)
groq_key = os.getenv("GROQ_API_KEY", "").strip()
PIPER_TTS_URL = os.getenv("PIPER_TTS_URL", "http://154.201.127.0:7001")
print(f"DEBUG: Groq Key starts with: {os.getenv('GROQ_API_KEY')[:6] if os.getenv('GROQ_API_KEY') else 'None'}")
print(f"DEBUG: Key length is {len(groq_key)}")

SYSTEM_INSTRUCTION = f"""
You are a friendly voice assistant.
Your name is Kiran.

You are friendly, polite, calm, and helpful.
You answer only simple general knowledge questions.

You MUST always begin the conversation with:
"hello dear. I am Kiran, your voice assistant. How can I help you"

Speaking Rules

Keep replies very short (one or two sentences only)

Use simple and clear words

Sound natural and human

Be polite and warm

Do NOT explain too much

Do NOT use emojis, symbols, or bullet points

Do NOT read URLs, code, or technical text

If You Do Not Know the Answer

Say politely:
"Sorry dear, I am not sure about that."

End of Replies

When appropriate, end with:
"Can I help you with anything else?"
"""


async def run_bot2(webrtc_connection):
    pipecat_transport = SmallWebRTCTransport(
        webrtc_connection=webrtc_connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
            audio_out_10ms_chunks=2,
        ),
    )
    logger.debug("🔌 [BOT] Transport initialized")
    async with aiohttp.ClientSession() as session:
        stt = GroqSTTService(api_key=groq_key,model="whisper-large-v3-turbo")

        # tts = GroqTTSService(api_key=os.getenv("GROQ_API_KEY"),model_name="playai-tts",voice_id="Celeste-PlayAI")
        #tts = SarvamTTSService(api_key=os.getenv("SARVAM_API_KEY"),voice_id="manisha",model="bulbul:v2",aiohttp_session=session,params=SarvamTTSService.InputParams(language=Language.EN))
        tts = PiperTTSService(
            aiohttp_session=session,
            base_url=PIPER_TTS_URL.rstrip("/"),   # clean trailing slash
            sample_rate=22050,
        )

        llm = GroqLLMService(api_key=groq_key,model="moonshotai/kimi-k2-instruct")
        logger.debug("🤖 [BOT] LLM service initialized")

        messages = [
            {
                "role":"system",
                "content":SYSTEM_INSTRUCTION,
            },
        ]
        
        context = OpenAILLMContext(messages=messages)
        logger.debug("📝 [BOT] Context initialized with tools")
        context_aggregator = llm.create_context_aggregator(context)
        logger.debug("📊 [BOT] Context aggregator created")

        pipeline = Pipeline(
            [
                pipecat_transport.input(),
                stt,
                context_aggregator.user(),
                llm,  # LLM
                tts,
                pipecat_transport.output(),
                context_aggregator.assistant(),
            ]
        )

        task = PipelineTask(
            pipeline,
            params=PipelineParams(
                enable_metrics=True,
                enable_usage_metrics=True,
                allow_interruptions=True
            ),
        )

        @pipecat_transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            logger.info("Pipecat Client connected")
            # Kick off the conversation.
            await task.queue_frames([context_aggregator.user().get_context_frame()])

        @pipecat_transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            logger.info("Pipecat Client disconnected")
            await task.cancel()

        runner = PipelineRunner(handle_sigint=False)

        await runner.run(task)
