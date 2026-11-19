"""The existing NAS Qwen graph behind native MPK's online engine interface.

The model graph, packed loader, tokenizer manager, and host ring protocol are
reused. Only the model runner changes: it builds resident slot tasks instead of
native MPK's batch-wide graph. One kernel invocation accepts live requests.
"""
from contextlib import contextmanager, chdir
from functools import partial
import importlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
NAS = HERE.parents[1]
ROOT = NAS.parents[1]
sys.path[:0] = [str(ROOT / 'python'), str(HERE.parent / 'qwen_decoder_layer')]

from reference import DEFAULT_CHECKPOINT
from prepare_prompt import _checkpoint
import demo as qwen_graph

DEFAULT_PACKED = Path('/work/hdd/bgpd/elu1/nas_hot_bins_weights_20261105T043850Z/packed_weights')


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


@contextmanager
def compile_options(output, work_capacity, control_capacity, slots=16, descriptors=16, all_ops=False):
    """Keep the validated FIFO and kernels; add no timing or scheduling policy."""
    module = importlib.import_module('mirage.mpk.persistent_kernel')
    original = module.get_compile_command

    def command(*args, **kwargs):
        cmd = [arg for arg in original(*args, **kwargs) if arg != '-arch=sm_90a']
        flags = [
            '-DMIRAGE_EXPERIMENTAL_MOE_BATCHING=1',
            '-DNAS_MOE_TOP_K=8', f'-DNAS_MOE_STATE_SLOTS={slots}', '-DNAS_MOE_LAYERS=48',
            f'-DNAS_MOE_POOL={descriptors}',
            '-DNAS_MOE_H=2048', '-DNAS_MOE_I=768',
            '-DNAS_SELECTOR_HISTOGRAM=0', '-DNAS_SELECTOR_FIFO=1',
            '-DNAS_FIFO_CACHE_OLDEST=1', '-DNAS_FIFO_SKIP_STATIC_CHECKS=1',
            '-DNAS_FIFO_HOT_RECORDS=1', '-DNAS_INVESTIGATE_COMPLETION_BUDGET=16',
            f'-DNAS_MOE_WORKER_QUEUE_LEN={work_capacity}',
            f'-DNAS_MOE_COMPLETION_QUEUE_LEN={work_capacity}',
            f'-DNAS_MOE_SCHED_QUEUE_LEN={control_capacity}',
        ]
        if all_ops:
            flags += ['-DNAS_BATCH_ALL_OPS=1', '-DNAS_ATTENTION_KV_HEADS=4']
        cmd[1:1] = flags
        save(output / 'compile_command.json', cmd)
        return cmd

    module.get_compile_command = command
    try:
        yield
    finally:
        module.get_compile_command = original


class ResidentModelRunner:
    """Minimal runner accepted by the unchanged native ``LLMEngine``.

    This isolated sweep varies S and the descriptor pool; P=4, one GPU,
    sixteen workers, and one scheduler remain fixed. A request budget bounds internal ring usage;
    it is not a requirement to preload requests or keep the GPU busy.
    """

    def __init__(self, *, output, checkpoint=DEFAULT_CHECKPOINT, packed_weights=DEFAULT_PACKED,
                 max_requests=64, ring_capacity=8, dense_batching='none',
                 slots=16, descriptors=16, shared_weights=None, weights_source=None,
                 all_ops_mode=None, row_batch_rows=1, row_timeout_us=0):
        if slots not in (16, 32, 64, 128) or descriptors not in (16, 32, 64):
            raise ValueError('Use a slot/pool configuration from this controlled sweep')
        if type(max_requests) is not int or max_requests <= 0:
            raise ValueError('max_requests must be positive')
        if ring_capacity <= 0 or ring_capacity & (ring_capacity - 1):
            raise ValueError('ring_capacity must be a positive power of two')
        if dense_batching not in ('none', 'qkv', 'wo', 'both'):
            raise ValueError('Unknown dense batching mode')
        if all_ops_mode not in (None, 'baseline', 'norm', 'topk', 'norm_topk', 'all'):
            raise ValueError('Unknown concrete-family batching mode')
        if not 1 <= row_batch_rows <= 16 or row_timeout_us < 0:
            raise ValueError('Row bins require threshold 1..16 and nonnegative timeout')
        joined_attention = all_ops_mode is not None
        # Baseline keeps the same joined graph but disables new bins. Omitting
        # the option preserves the original per-head attention graph.
        os.environ.pop('MIRAGE_BATCH_FAMILIES', None)
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=False)
        self.output = output
        self.error = None
        self.started = time.monotonic()

        for key in ('NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS', 'MIRAGE_RESIDENT_SLOT_ITERATIONS'):
            if os.environ.get(key):
                raise ValueError(f'Unset {key} for this controlled demo')
        os.environ.update(MIRAGE_HOME=str(ROOT), MIRAGE_ROOT=str(ROOT),
            MIRAGE_TASK_GRAPH_MODE='resident_data', MIRAGE_RESIDENT_EXECUTION_MODE='scheduler_dispatch',
            MIRAGE_DENSE_BATCHING=dense_batching, MIRAGE_MOE_BATCH_ROWS='8', MIRAGE_MOE_TIMEOUT_US='100',
            MIRAGE_DENSE_BATCH_ROWS='8', MIRAGE_DENSE_TIMEOUT_US='100',
            MIRAGE_MOE_EARLY_COALESCE='0', MIRAGE_MOE_DEADLINE_COALESCE='0',
            MIRAGE_COMPARE_SEQUENCE_REPEATS='1', MPK_MAX_TOKENS_PER_REQUEST='64')

        if all_ops_mode is not None:
            os.environ.update(MIRAGE_ROW_BATCH_ROWS=str(row_batch_rows),
                              MIRAGE_ROW_TIMEOUT_US=str(row_timeout_us))
        import torch
        import mirage as mi
        import mirage.core
        from transformers import AutoTokenizer, Qwen3MoeConfig
        from mirage.engine.model_runner import ModelRunner, RunnerConfig
        from mirage.mpk.resident_online_runtime import ResidentOnlineRuntime
        from packed_weights import load_for_experiment
        torch.cuda.set_device(0)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        if torch.cuda.get_device_capability(0) != (9, 0):
            raise ValueError('This model graph uses the validated Hopper kernels')
        if not all(Path(path).resolve().is_relative_to(ROOT) for path in (mi.__file__, mirage.core.__file__)):
            raise RuntimeError('Imported Mirage must come from this isolated checkout')
        manifest, snapshot, _ = _checkpoint(checkpoint)
        config = Qwen3MoeConfig.from_json_file(str(snapshot / 'config.json'))
        config._attn_implementation = 'eager'
        if (config.hidden_size, config.moe_intermediate_size, config.num_experts,
                config.num_experts_per_tok, config.num_hidden_layers) != (2048, 768, 128, 8, 48):
            raise ValueError('Use the validated Qwen3-30B-A3B checkpoint')
        save(output / 'environment.json', dict(python=sys.executable, mirage=mi.__file__,
            extension=mirage.core.__file__, torch=torch.__version__, gpu=str(torch.cuda.get_device_properties(0)),
            node=os.uname().nodename, job=os.getenv('SLURM_JOB_ID'), model=manifest['model'],
            revision=manifest['revision'], slots=slots, descriptors=descriptors, workers=16, schedulers=1, chunk_rows=4,
            layers=48, max_requests=max_requests, ring_capacity=ring_capacity, max_sequence_length=64,
            dense_batching=dense_batching, threshold=8, timeout_us=100, completion_budget=16,
            all_ops_mode=all_ops_mode, row_batch_rows=row_batch_rows, row_timeout_us=row_timeout_us,
            task_trace=False, scheduling='unchanged FIFO hot records; oldest eligible bin'))

        self.progress('load_packed_weights')
        owners = json.loads((snapshot / 'model.safetensors.index.json').read_text())['weight_map']
        # Pool configurations run sequentially in one process. Reuse precisely
        # the same verified GPU weight allocations; finalize only graph/runtime
        # storage between configurations, after the invocation has stopped.
        if shared_weights is None:
            self.weights = load_for_experiment(torch, config, snapshot, owners, self.progress,
                Path(packed_weights), output / 'loading.json', compare_legacy=False)
        else:
            self.weights = shared_weights
            save(output / 'loading.json', dict(reused_verified_weights=True,
                original_loading_report=str(weights_source)))
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        # Reuse native TokenizerManager, but keep Qwen's explicit no-thinking
        # template setting from our 64-position model demo.
        self.tokenizer.apply_chat_template = partial(self.tokenizer.apply_chat_template, enable_thinking=False)

        allocation = RunnerConfig(model=str(snapshot), max_num_batched_requests=slots,
            max_num_batched_tokens=slots * 4, max_seq_length=64, max_num_pages=slots,
            page_size=64, pinned_ring_capacity=ring_capacity)
        self.meta = ModelRunner._allocate_meta_tensors(allocation)
        self.pk = mi.PersistentKernel(mode='online_pinned', world_size=1, mpi_rank=0,
            num_workers=16, num_local_schedulers=1, num_remote_schedulers=0,
            max_seq_length=64, max_num_batched_requests=slots, max_num_batched_tokens=slots * 4,
            max_num_pages=slots, page_size=64, pinned_ring_capacity=ring_capacity,
            meta_tensors=self.meta, profiler_tensor=None, trace_name='', spec_decode_config=None,
            use_cutlass_kernel=True, task_graph_mode='resident_data', eos_token_id=self.tokenizer.eos_token_id)
        self.progress('build_graph')
        # Register the dense markers even with batching off, so the four modes
        # retain identical logical graphs and may be compared later.
        self.buffers = qwen_graph.build_graph(self.pk, torch, self.weights, slots, 48,
            readout=True, chunk_rows=4, dense_markers=True, joined_attention=joined_attention)
        graph = json.loads(self.pk.generate_task_graph()['json_file'])
        self.pk.set_request_slots(qwen_graph.assign_slots(graph, self.buffers, slots))
        graph = json.loads(self.pk.generate_task_graph()['json_file'])
        mapping, validation = qwen_graph.validate_graph(graph, slots, 48, readout=True, chunk_rows=4,
            joined_attention=joined_attention)
        save(output / 'native_graph.json', graph)
        save(output / 'mapping.json', mapping)
        save(output / 'graph_validation.json', validation)
        if all_ops_mode is not None:
            # Name concrete families: final and transformer norms share a type.
            sys.path.insert(0, str(NAS / 'experiments/all_ops_bins'))
            from families import configure_families
            manifest = configure_families(graph, all_ops_mode, 48,
                                          dense_batching=dense_batching)
            save(output / 'families.json', manifest)

        # Keep the proven finite ContextIO storage/queue bounds. New requests
        # fill these buffers on-device when admitted, not before launch.
        contexts = max_requests * 64
        self.inputs = torch.full((contexts, 1), -1, dtype=torch.int64, device='cuda')
        self.prompt_lengths = torch.zeros(max_requests, dtype=torch.int32, device='cuda')
        self.generated_lengths = torch.zeros_like(self.prompt_lengths)
        self.history = torch.full((contexts, 1), -1, dtype=torch.int64, device='cuda')
        self.saved_hidden = torch.empty((contexts, qwen_graph.H), dtype=torch.bfloat16, device='cuda')
        work_per_slot = [0] * slots
        for row in mapping:
            members = (8 if row['operator'] in ('gate_up', 'down') else
                       4 if joined_attention and row['operator'] == 'attention' else 1)
            work_per_slot[row['slot']] += members
        # Bound one item per token/member. Attention bins fan out into separate
        # CTAs, so their joined logical task charges four items per consumed row.
        bound = contexts * max(work_per_slot)
        work_capacity = qwen_graph.next_power_of_two(bound + 2)
        control_capacity = qwen_graph.next_power_of_two(2 * contexts + 3)
        save(output / 'queue_capacity_proof.json', dict(max_requests=max_requests,
            consumed_row_bound=contexts, compute_bound=bound, worker=work_capacity,
            completion=work_capacity, scheduler=control_capacity))
        self.progress('compile')
        # Native online compilation writes ./permanent_output_dir/test.so.
        # Replacing that file does not unload the previous Python extension.
        # Keep each configuration at a unique absolute path, while preserving
        # the original compiler API and sharing only read-only GPU weights.
        with chdir(output), compile_options(output, work_capacity, control_capacity, slots, descriptors,
                                                all_ops=all_ops_mode is not None):
            self.pk.compile(context_io=(self.inputs, self.saved_hidden, self.buffers['slot_ids'],
                                        self.buffers['layer47_final']),
                context_prefill=(self.prompt_lengths, self.generated_lengths), context_chunk_size=4,
                context_autoregressive=(self.buffers['predicted_tokens'], self.history),
                resident_online_max_requests=max_requests, output_dir=str(output))
        save(output / "compile_command.json", self.pk._compile_command)
        self.runtime = ResidentOnlineRuntime(self.pk, vocab_size=config.vocab_size)
        # Keep native host token copies free to use the default stream while
        # this long-lived invocation waits for its workers on another stream.
        self.launch_stream = torch.cuda.Stream()
        self.launch_stream.wait_stream(torch.cuda.current_stream())
        self.progress('ready')

    def progress(self, phase, **details):
        status = dict(phase=phase, elapsed_seconds=time.monotonic() - self.started, **details)
        save(self.output / 'status.json', status)
        print(json.dumps(status), flush=True)

    def __call__(self):
        """LLMEngine owns this thread and launches it once for the session."""
        import torch
        try:
            torch.cuda.set_device(0)
            with torch.inference_mode():
                self.pk(default_stream=self.launch_stream)
                self.pk.wait()
        except BaseException as error:
            self.error = repr(error)
            self.progress('execution_failed', error=self.error)
            raise

    def finalize(self):
        """Call only after engine.close() has stopped the persistent kernel."""
        self.pk.finalize()
