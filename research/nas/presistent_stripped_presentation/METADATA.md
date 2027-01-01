# 1. Metadata constructed from the compiler JSON

| Field | Purpose |
|---|---|
| [`all_tasks`](runtime_header.h#L355) | Native task descriptors |
| [`resident_tasks`](resident_runtime_header.h#L380) | Operator family descriptors |
| [`all_data`](resident_runtime_header.h#L381) | Per-DataId tensor bindings |
| [`data_edge_offsets`](resident_runtime_header.h#L382), [`data_edge_targets`](resident_runtime_header.h#L383) | DAG adjacency lists |
| [`data_initial_predecessor_counts`](resident_runtime_header.h#L384) | Initial dependency counts |
| [`task_to_data_id`](resident_runtime_header.h#L388), [`data_to_task_id`](resident_runtime_header.h#L389) | Bidirectional ID mapping |
| [`data_slot_ids`](resident_runtime_header.h#L302) | DataId → slot |
| [`slot_data_offsets`](resident_runtime_header.h#L315), [`slot_data_ids`](resident_runtime_header.h#L316) | Slot → DataIds in topological order |
| [`slot_num_terminal_data`](resident_runtime_header.h#L307) | Number of terminal nodes per slot |
| [`first_data_ids`](resident_runtime_header.h#L408) | Root nodes |

[Back to section 5](REVIEW.md#5-from-json-to-runtime-operators)
