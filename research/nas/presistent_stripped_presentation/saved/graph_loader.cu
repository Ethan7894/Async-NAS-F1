#define MIRAGE_RESIDENT_EXECUTION_MODE_VALUE 0
#define MIRAGE_STREAMING_BASE_EXECUTION_MODE_VALUE 0
#include "resident_persistent_kernel.cuh"
#include <nlohmann/json.hpp>
#include <fstream>
#include <filesystem>
using json = nlohmann::json;
using namespace mirage::runtime;
std::string g_task_graph_json_path;
size_t get_event_id(int my_gpu_id, size_t event_pos, bool nvshmem_event) {
  size_t event_id = ((static_cast<size_t>(my_gpu_id) << 32) | event_pos);
  if (nvshmem_event) {
    event_id = event_id | EVENT_NVSHMEM_TAG;
  }
  return event_id;
}

void construct_task_graph(int num_gpus,
                          int my_gpu_id,
                          std::vector<FullTaskDesc> &all_tasks,
                          std::vector<EventDesc> &all_events,
                          std::vector<TaskId> &first_tasks,
                          std::vector<ResidentTaskDesc> &resident_tasks,
                          std::vector<FullDataDesc> &all_fulldata,
                          std::vector<DataEdgeDesc> &data_edges,
                          std::vector<DataId> &first_data_ids,
                          std::vector<DataId> &task_to_data_id,
                          RequestSlotCompletionMetadata &request_slot_completion,
                          std::map<std::string, void*> const &all_tensors) {
  std::string json_path = g_task_graph_json_path;
  if (json_path.empty()) {
    std::filesystem::path file_path(__FILE__);
    json_path = file_path.parent_path().string()+"/task_graph.json";
  }
  std::ifstream json_file(json_path);
  if (!json_file) throw std::runtime_error("Cannot open resident task graph: " + json_path);
  nlohmann::json json_task_graph;
  json_file >> json_task_graph;
  for (json const &task : json_task_graph["all_tasks"]) {
    FullTaskDesc task_desc(static_cast<TaskType>(task.at("task_type")),
                task.at("variant_id"));
    if (task.contains("profiler_group_id")) {
      task_desc.profiler_group_id = task.at("profiler_group_id").get<uint32_t>();
    }
    task_desc.task_metadata.request_id = task.at("request_id").get<int>();
    task_desc.task_metadata.expert_offset = task.at("expert_offset").get<int>();
    task_desc.task_metadata.kv_idx = task.at("kv_idx").get<int>();
    task_desc.task_metadata.merge_task_offset = task.at("merge_task_offset").get<int>();
    task_desc.task_metadata.task_offset = task.at("task_offset").get<int>();
    if (task.at("trigger_event").is_number_integer()) {
      task_desc.trigger_event = task.at("trigger_event").get<unsigned long long int>();
    }
    else {
      assert(false);
    }
    if (task.at("dependent_event").is_number_integer()) {
      task_desc.dependent_event = task.at("dependent_event").get<unsigned long long int>();
    }
    else {
      assert(false);
    }
    task_desc.num_inputs = 0;
    for (json const &tensor : task["inputs"]) {
      TensorDesc input;
      std::string name = tensor.at("base_ptr").get<std::string>();
      assert(all_tensors.find(name) != all_tensors.end());
      off_t offset = tensor.at("offset").get<off_t>();
      input.base_ptr = static_cast<char*>(all_tensors.at(name))+offset;
      assert(tensor.at("dims").size() == tensor.at("strides").size());
      input.num_dims = tensor.at("dims").size();
      input.data_type = tensor.at("data_type").get<int>();
      for (int i = 0; i < input.num_dims; i++) {
        input.dim[i] = tensor["dims"][i].get<int>();
        input.stride[i] = tensor["strides"][i].get<int>();
      }
      task_desc.inputs[task_desc.num_inputs++] = input;
    }
    task_desc.num_outputs = 0;
    for (json const &tensor : task["outputs"]) {
      TensorDesc output;
      std::string name = tensor.at("base_ptr").get<std::string>();
      assert(all_tensors.find(name) != all_tensors.end());
      off_t offset = tensor.at("offset").get<off_t>();
      output.base_ptr = static_cast<char*>(all_tensors.at(name))+offset;
      assert(tensor.at("dims").size() == tensor.at("strides").size());
      output.num_dims = tensor.at("dims").size();
      output.data_type = tensor.at("data_type").get<int>();
      for (int i = 0; i < output.num_dims; i++) {
        output.dim[i] = tensor["dims"][i];
        output.stride[i] = tensor["strides"][i];
      }
      task_desc.outputs[task_desc.num_outputs++] = output;
    }
    #ifdef MPK_ENABLE_TMA
    if (task.at("task_type") > TASK_HOPPER_TASK_BEGIN && task.at("task_type") < TASK_HOPPER_TASK_END) {
      create_tma_desc_by_task(task_desc);
    }
    if (task.at("task_type") > TASK_SM100_TMA_START_TASK && task.at("task_type") < TASK_SM100_TMA_END_TASK) {
      create_tma_desc_by_task(task_desc);
    }
    #endif
    all_tasks.push_back(task_desc);
    if (task.contains("data_id")) {
      task_to_data_id.push_back(task.at("data_id").get<uint32_t>());
      } else {
        task_to_data_id.push_back(DATA_INVALID_ID);
      }
    }
    json event_jsons = json_task_graph.contains("control_events") ? json_task_graph["control_events"] : json_task_graph["all_events"];
    for (json const &e : event_jsons) {
      EventType event_type = static_cast<EventType>(e.at("event_type").get<int>());
      int num_triggers = e.at("num_triggers").get<int>();
      int first_task_id = e.at("first_task_id").get<int>();
      int last_task_id = e.at("last_task_id").get<int>();
      all_events.push_back(EventDesc(event_type, num_triggers, first_task_id, last_task_id));
    }
    for (json const &t : json_task_graph["first_tasks"]) {
      first_tasks.push_back(t.get<int>());
    }
    if (json_task_graph.contains("resident_tasks")) {
      for (json const &task : json_task_graph["resident_tasks"]) {
        ResidentTaskDesc resident_task(static_cast<TaskType>(task.at("task_type").get<int>()),
                                     task.at("variant_id").get<int>());
        resident_task.profiler_group_id = task.at("profiler_group_id").get<uint32_t>();
        resident_task.num_inputs = task.at("num_inputs").get<int>();
        resident_task.num_outputs = task.at("num_outputs").get<int>();
        resident_task.execution_kind = task.contains("execution_kind") ? task.at("execution_kind").get<uint32_t>() : static_cast<uint32_t>(RESIDENT_TASK_EXECUTION_PRELAUNCHED);
        resident_task.max_parallelism = task.at("max_parallelism").get<int>();
        resident_task.total_data_count = task.at("total_data_count").get<int>();
        resident_tasks.push_back(resident_task);
      }
    }
    if (json_task_graph.contains("all_data")) {
      for (json const &task : json_task_graph["all_data"]) {
        FullDataDesc data_desc;
        data_desc.resident_task_id = task.at("resident_task_id").get<uint32_t>();
        data_desc.profiler_group_id = task.at("profiler_group_id").get<uint32_t>();
        data_desc.initial_predecessor_count = task.at("initial_predecessor_count").get<int>();
        if (task.contains("trigger_event") && task.at("trigger_event").is_number_integer()) {
          data_desc.trigger_event = task.at("trigger_event").get<unsigned long long int>();
        }
        if (task.contains("dependent_event") && task.at("dependent_event").is_number_integer()) {
          data_desc.dependent_event = task.at("dependent_event").get<unsigned long long int>();
        }
        data_desc.task_metadata.request_id = task.at("request_id").get<int>();
        data_desc.task_metadata.expert_offset = task.at("expert_offset").get<int>();
        data_desc.task_metadata.kv_idx = task.at("kv_idx").get<int>();
        data_desc.task_metadata.merge_task_offset = task.at("merge_task_offset").get<int>();
        data_desc.task_metadata.task_offset = task.at("task_offset").get<int>();
        int input_idx = 0;
        for (json const &tensor : task["inputs"]) {
          TensorDesc input;
          std::string name = tensor.at("base_ptr").get<std::string>();
          assert(all_tensors.find(name) != all_tensors.end());
          off_t offset = tensor.at("offset").get<off_t>();
          input.base_ptr = static_cast<char*>(all_tensors.at(name))+offset;
          input.num_dims = tensor.at("dims").size();
          input.data_type = tensor.at("data_type").get<int>();
          for (int i = 0; i < input.num_dims; i++) {
            input.dim[i] = tensor["dims"][i].get<int>();
            input.stride[i] = tensor["strides"][i].get<int>();
          }
          data_desc.inputs[input_idx++] = input;
        }
        int output_idx = 0;
        for (json const &tensor : task["outputs"]) {
          TensorDesc output;
          std::string name = tensor.at("base_ptr").get<std::string>();
          assert(all_tensors.find(name) != all_tensors.end());
          off_t offset = tensor.at("offset").get<off_t>();
          output.base_ptr = static_cast<char*>(all_tensors.at(name))+offset;
          output.num_dims = tensor.at("dims").size();
          output.data_type = tensor.at("data_type").get<int>();
          for (int i = 0; i < output.num_dims; i++) {
            output.dim[i] = tensor["dims"][i].get<int>();
            output.stride[i] = tensor["strides"][i].get<int>();
          }
          data_desc.outputs[output_idx++] = output;
        }
        #ifdef MPK_ENABLE_TMA
        if (data_desc.resident_task_id < resident_tasks.size()) {
          create_tma_desc_by_data(resident_tasks.at(data_desc.resident_task_id), data_desc);
        }
        #endif
        all_fulldata.push_back(data_desc);
      }
    }
    if (json_task_graph.contains("data_edges")) {
      for (json const &edge : json_task_graph["data_edges"]) {
        data_edges.push_back(DataEdgeDesc(edge.at("src_data_id").get<uint32_t>(), edge.at("dst_data_id").get<uint32_t>()));
      }
    }
    if (json_task_graph.contains("first_data_ids")) {
      for (json const &data_id : json_task_graph["first_data_ids"]) {
        first_data_ids.push_back(data_id.get<uint32_t>());
      }
    }
    if (json_task_graph.contains("request_slot_metadata_version")) {
      if (json_task_graph.at("request_slot_metadata_version").get<int>() != 1) {
        throw std::runtime_error("Unsupported request-slot metadata version");
      }
      uint32_t num_slots = json_task_graph.at("num_request_slots").get<uint32_t>();
      if (num_slots == 0 || num_slots > all_fulldata.size()) {
        throw std::runtime_error("Invalid number of request slots");
      }
      request_slot_completion.data_slot_ids =
          json_task_graph.at("data_slot_ids").get<std::vector<uint32_t>>();
      request_slot_completion.num_terminal_data.assign(num_slots, 0u);
      for (auto const &slot : json_task_graph.at("request_slots")) {
        uint32_t slot_id = slot.at("slot_id").get<uint32_t>();
        uint32_t count = slot.at("num_terminal_data").get<uint32_t>();
        if (slot_id >= num_slots || count == 0 ||
            request_slot_completion.num_terminal_data[slot_id] != 0) {
          throw std::runtime_error("Invalid or duplicate request-slot terminal count");
        }
        request_slot_completion.num_terminal_data[slot_id] = count;
      }
    }
  }
