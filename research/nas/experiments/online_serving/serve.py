#!/usr/bin/env python3
"""Serve NAS using native MPK's engine, HTTP handlers and pinned transport."""
import argparse
from contextlib import asynccontextmanager
from pathlib import Path

from runner import ResidentModelRunner, DEFAULT_CHECKPOINT, DEFAULT_PACKED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--packed-weights', type=Path, default=DEFAULT_PACKED)
    parser.add_argument('--max-requests', type=int, default=64)
    parser.add_argument('--ring-capacity', type=int, default=8)
    parser.add_argument('--dense-batching', choices=['none', 'qkv', 'wo', 'both'], default='none')
    parser.add_argument('--all-ops-mode', choices=['baseline', 'norm', 'topk', 'norm_topk', 'all'],
                        help='Select binned families. Mode all also bins final RMSNorm, the LM head, and argmax.')
    parser.add_argument('--row-batch-rows', type=int, default=1)
    parser.add_argument('--row-timeout-us', type=int, default=0)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--request-timeout', type=float, default=300)
    args = parser.parse_args()

    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from mirage.engine.llm_engine import LLMEngine
    from mirage.engine.launch_server import chat_completions, completions

    @asynccontextmanager
    async def lifespan(app):
        runner = ResidentModelRunner(output=args.output, checkpoint=args.checkpoint,
            packed_weights=args.packed_weights, max_requests=args.max_requests,
            ring_capacity=args.ring_capacity, dense_batching=args.dense_batching,
            all_ops_mode=args.all_ops_mode, row_batch_rows=args.row_batch_rows,
            row_timeout_us=args.row_timeout_us)
        app.state.engine = LLMEngine(runner)
        app.state.request_timeout = args.request_timeout
        try:
            yield
        finally:
            # Stop HTTP submissions and finish/release their results first.
            # The native engine then publishes shutdown and joins its GPU thread.
            app.state.engine.close()
            runner.finalize()

    app = FastAPI(title='NAS bounded online serving', lifespan=lifespan)
    # Endpoint implementations are unchanged native MPK functions. They resolve
    # the engine from request.app.state, so no copy of their protocol is needed.
    app.add_api_route('/v1/chat/completions', chat_completions, methods=['POST'])
    app.add_api_route('/v1/completions', completions, methods=['POST'])

    @app.exception_handler(ValueError)
    async def bad_prompt(request: Request, error: ValueError):
        return JSONResponse(status_code=400, content={'error': str(error)})

    @app.exception_handler(RuntimeError)
    async def unavailable(request: Request, error: RuntimeError):
        # In particular, the bounded session returns 503 after its admission
        # budget is exhausted. Already accepted requests continue normally.
        return JSONResponse(status_code=503, content={'error': str(error)})

    @app.exception_handler(TimeoutError)
    async def timed_out(request: Request, error: TimeoutError):
        return JSONResponse(status_code=504, content={'error': str(error)})

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
