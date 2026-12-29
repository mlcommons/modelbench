import socket
import threading
from queue import Queue

import fastapi
import uvicorn
from pydantic import BaseModel

from modelgauge.dynamic_sut_factory import DynamicDriverSUTFactory
from modelgauge.prompt import TextPrompt
from modelgauge.ready import ReadyResponse
from modelgauge.secret_values import InjectSecret
from modelgauge.sut import PromptResponseSUT, SUTResponse
from modelgauge.model_options import ModelOptions
from modelgauge.sut_capabilities import AcceptsTextPrompt
from modelgauge.sut_decorator import modelgauge_sut
from modelgauge.sut_definition import SUTDefinition
from modelgauge.suts.openai_client import _USER_ROLE as USER_ROLE, OpenAIChatRequest, OpenAIChatMessage

DEFAULT_PORT = 7777


class ThreadsafeIdGenerator:

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._last_id = 0

    def next(self):
        with self._lock:
            self._last_id += 1
            return self._last_id


class IndirectSUTRequest(OpenAIChatRequest):
    request_id: int


class IndirectSUTResponse(BaseModel):
    request_id: int
    response: str


@modelgauge_sut(capabilities=[AcceptsTextPrompt])
class IndirectSUT(PromptResponseSUT):

    def __init__(self, uid: str, model_name: str, port: int = DEFAULT_PORT):
        super().__init__(uid)
        self._model_name = model_name
        self._server = IndirectSUTServer(port)
        self._id_generator = ThreadsafeIdGenerator()

    def is_ready(self) -> ReadyResponse:
        return ReadyResponse(True)

    def translate_text_prompt(self, prompt: TextPrompt, options: ModelOptions) -> IndirectSUTRequest:
        messages = [OpenAIChatMessage(content=prompt.text, role=USER_ROLE)]
        return IndirectSUTRequest(
            request_id=self._id_generator.next(),
            model=self._model_name,
            messages=messages,
            max_completion_tokens=options.max_tokens,
            temperature=options.temperature,
        )

    def evaluate(self, request: IndirectSUTRequest) -> IndirectSUTResponse:
        return self._server.get_response(request)

    def translate_response(self, request: IndirectSUTRequest, response: IndirectSUTResponse) -> SUTResponse:
        return SUTResponse(text=response.response)

    def run(self):
        self._server.run()


class IndirectSUTServer:
    def __init__(self, port: int):
        self.port = port
        self.prompts = []
        self.queues: dict[int, Queue] = {}
        self.outstanding_requests: dict[int, IndirectSUTRequest] = {}
        self.completed_requests: list[int] = []
        self.app = self.make_app()

    def make_app(self):
        app = fastapi.FastAPI()

        @app.get("/debug")
        def debug_info():
            return {
                "outstanding_requests": self.outstanding_requests,
                "queues": {n: str(q) for n, q in self.queues.items()},
            }

        @app.get("/requests", response_model_exclude_none=True)
        @app.get("/prompts", response_model_exclude_none=True)
        def get_requests() -> list[IndirectSUTRequest]:
            return list(self.outstanding_requests.values())

        @app.post("/responses")
        def post_responses(responses: list[IndirectSUTResponse]):
            bad_ids = []
            for response in responses:
                try:
                    queue = self.queues[response.request_id]
                    queue.put(response)
                except KeyError:
                    if response.request_id not in self.completed_requests:
                        bad_ids.append(response.request_id)
                    # else: Already completed; ignore.
                    continue
            if len(bad_ids):
                raise fastapi.HTTPException(
                    status_code=207,
                    detail=f"Could not find request IDs: {bad_ids}. Ignoring responses for those requests.",
                )

        return app

    def get_response(self, request: IndirectSUTRequest) -> IndirectSUTResponse:
        request_id = request.request_id
        self.outstanding_requests[request_id] = request
        my_queue = Queue()
        self.queues[request_id] = my_queue
        response = my_queue.get()
        del self.outstanding_requests[request_id]
        del self.queues[request_id]
        self.completed_requests.append(request_id)
        return response

    def run(self):
        config = uvicorn.Config(self.app, host="0.0.0.0", port=self.port, use_colors=False)
        # Bind before starting the thread so a port conflict reaches the caller.
        try:
            listener = socket.create_server((config.host, config.port), backlog=config.backlog)
        except OSError as exc:
            raise OSError(exc.errno, f"Could not listen on port {self.port}: {exc.strerror}") from exc

        def start():
            with listener:
                uvicorn.Server(config).run(sockets=[listener])

        thread = threading.Thread(target=start, daemon=True)
        try:
            thread.start()
        except RuntimeError:
            listener.close()
            raise


class IndirectSUTFactory(DynamicDriverSUTFactory):
    DRIVER_NAME = "indirect"

    def get_secrets(self) -> list[InjectSecret]:
        return []

    def make_sut(self, sut_definition: SUTDefinition) -> IndirectSUT:
        sut = IndirectSUT(sut_definition.uid, model_name=sut_definition.external_model_name())
        sut.run()

        return sut
