#include <lean/lean.h>
#include <shaderc/shaderc.h>
#include <vulkan/vulkan.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  VkInstance instance;
  VkPhysicalDevice physical_device;
  VkDevice device;
  VkQueue queue;
  uint32_t queue_family;
  VkCommandPool command_pool;
  VkFence fence;
  shaderc_compiler_t compiler;
  shaderc_compile_options_t compile_options;
  char device_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
} GleanVkContext;

typedef struct {
  lean_object *ctx_obj;
  GleanVkContext *ctx;
  VkBuffer buffer;
  VkDeviceMemory memory;
  void *mapped;
  size_t byte_size;
} GleanVkBuffer;

typedef struct {
  VkShaderModule shader;
  VkDescriptorSetLayout desc_layout;
  VkPipelineLayout pipe_layout;
  VkPipeline pipeline;
  VkDescriptorPool desc_pool;
  VkDescriptorSet desc_set;
  uint32_t groups_x;
  uint32_t groups_y;
  uint32_t groups_z;
  lean_object **buffer_objs;
  size_t num_buffers;
} GleanVkDispatchNode;

typedef struct {
  lean_object *ctx_obj;
  GleanVkContext *ctx;
  GleanVkDispatchNode *nodes;
  size_t num_nodes;
  size_t capacity;
  bool finalized;
} GleanVkGraphBuilder;

typedef struct {
  lean_object *ctx_obj;
  GleanVkContext *ctx;
  GleanVkDispatchNode *nodes;
  size_t num_nodes;
  VkCommandBuffer cmd;
} GleanVkGraph;

static lean_external_class *g_ctx_class = NULL;
static lean_external_class *g_buf_class = NULL;
static lean_external_class *g_builder_class = NULL;
static lean_external_class *g_graph_class = NULL;

static lean_obj_res io_error(const char *msg) {
  return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(msg)));
}

static lean_obj_res vk_error(const char *what, VkResult res) {
  char buf[256];
  snprintf(buf, sizeof(buf), "vulkan: %s failed (VkResult = %d)", what, (int)res);
  return io_error(buf);
}

static void visit_child(lean_object *child, b_lean_obj_arg f) {
  if (child != NULL) {
    lean_inc(f);
    lean_inc(child);
    lean_dec(lean_apply_1(f, child));
  }
}

static void destroy_node(VkDevice device, GleanVkDispatchNode *node) {
  if (node->pipeline != VK_NULL_HANDLE)
    vkDestroyPipeline(device, node->pipeline, NULL);
  if (node->pipe_layout != VK_NULL_HANDLE)
    vkDestroyPipelineLayout(device, node->pipe_layout, NULL);
  if (node->desc_pool != VK_NULL_HANDLE)
    vkDestroyDescriptorPool(device, node->desc_pool, NULL);
  if (node->desc_layout != VK_NULL_HANDLE)
    vkDestroyDescriptorSetLayout(device, node->desc_layout, NULL);
  if (node->shader != VK_NULL_HANDLE)
    vkDestroyShaderModule(device, node->shader, NULL);
  for (size_t i = 0; i < node->num_buffers; i++) {
    lean_dec(node->buffer_objs[i]);
  }
  free(node->buffer_objs);
}

static void ctx_finalize(void *p) {
  GleanVkContext *ctx = (GleanVkContext *)p;
  if (ctx->device != VK_NULL_HANDLE) {
    vkDeviceWaitIdle(ctx->device);
    if (ctx->fence != VK_NULL_HANDLE)
      vkDestroyFence(ctx->device, ctx->fence, NULL);
    if (ctx->command_pool != VK_NULL_HANDLE)
      vkDestroyCommandPool(ctx->device, ctx->command_pool, NULL);
    vkDestroyDevice(ctx->device, NULL);
  }
  if (ctx->instance != VK_NULL_HANDLE)
    vkDestroyInstance(ctx->instance, NULL);
  if (ctx->compile_options != NULL)
    shaderc_compile_options_release(ctx->compile_options);
  if (ctx->compiler != NULL)
    shaderc_compiler_release(ctx->compiler);
  free(ctx);
}

static void ctx_foreach(void *p, b_lean_obj_arg f) {
  (void)p;
  (void)f;
}

static void buf_finalize(void *p) {
  GleanVkBuffer *buf = (GleanVkBuffer *)p;
  VkDevice device = buf->ctx->device;
  if (buf->mapped != NULL)
    vkUnmapMemory(device, buf->memory);
  if (buf->buffer != VK_NULL_HANDLE)
    vkDestroyBuffer(device, buf->buffer, NULL);
  if (buf->memory != VK_NULL_HANDLE)
    vkFreeMemory(device, buf->memory, NULL);
  lean_dec(buf->ctx_obj);
  free(buf);
}

static void buf_foreach(void *p, b_lean_obj_arg f) {
  GleanVkBuffer *buf = (GleanVkBuffer *)p;
  visit_child(buf->ctx_obj, f);
}

static void builder_finalize(void *p) {
  GleanVkGraphBuilder *gb = (GleanVkGraphBuilder *)p;
  if (!gb->finalized) {
    for (size_t i = 0; i < gb->num_nodes; i++) {
      destroy_node(gb->ctx->device, &gb->nodes[i]);
    }
    free(gb->nodes);
  }
  lean_dec(gb->ctx_obj);
  free(gb);
}

static void builder_foreach(void *p, b_lean_obj_arg f) {
  GleanVkGraphBuilder *gb = (GleanVkGraphBuilder *)p;
  visit_child(gb->ctx_obj, f);
  if (!gb->finalized) {
    for (size_t i = 0; i < gb->num_nodes; i++) {
      for (size_t j = 0; j < gb->nodes[i].num_buffers; j++) {
        visit_child(gb->nodes[i].buffer_objs[j], f);
      }
    }
  }
}

static void graph_finalize(void *p) {
  GleanVkGraph *g = (GleanVkGraph *)p;
  VkDevice device = g->ctx->device;
  if (g->cmd != VK_NULL_HANDLE)
    vkFreeCommandBuffers(device, g->ctx->command_pool, 1, &g->cmd);
  for (size_t i = 0; i < g->num_nodes; i++) {
    destroy_node(device, &g->nodes[i]);
  }
  free(g->nodes);
  lean_dec(g->ctx_obj);
  free(g);
}

static void graph_foreach(void *p, b_lean_obj_arg f) {
  GleanVkGraph *g = (GleanVkGraph *)p;
  visit_child(g->ctx_obj, f);
  for (size_t i = 0; i < g->num_nodes; i++) {
    for (size_t j = 0; j < g->nodes[i].num_buffers; j++) {
      visit_child(g->nodes[i].buffer_objs[j], f);
    }
  }
}

static void ensure_classes(void) {
  if (g_ctx_class == NULL) {
    g_ctx_class = lean_register_external_class(ctx_finalize, ctx_foreach);
    g_buf_class = lean_register_external_class(buf_finalize, buf_foreach);
    g_builder_class = lean_register_external_class(builder_finalize, builder_foreach);
    g_graph_class = lean_register_external_class(graph_finalize, graph_foreach);
  }
}

static int device_priority(VkPhysicalDeviceType t) {
  switch (t) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 3;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 2;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 1;
    default: return 0;
  }
}

static bool find_compute_queue_family(VkPhysicalDevice dev, uint32_t *out_family) {
  uint32_t count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(dev, &count, NULL);
  if (count == 0) return false;
  VkQueueFamilyProperties *props = calloc(count, sizeof(VkQueueFamilyProperties));
  if (!props) return false;
  vkGetPhysicalDeviceQueueFamilyProperties(dev, &count, props);
  bool found = false;
  for (uint32_t i = 0; i < count; i++) {
    if (props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
      *out_family = i;
      found = true;
      break;
    }
  }
  free(props);
  return found;
}

static bool find_memory_type(
    VkPhysicalDevice dev,
    uint32_t type_bits,
    VkMemoryPropertyFlags required,
    VkMemoryPropertyFlags forbidden,
    uint32_t *out_index) {
  VkPhysicalDeviceMemoryProperties mem;
  vkGetPhysicalDeviceMemoryProperties(dev, &mem);
  for (uint32_t i = 0; i < mem.memoryTypeCount; i++) {
    VkMemoryPropertyFlags flags = mem.memoryTypes[i].propertyFlags;
    if ((type_bits & (1u << i)) &&
        (flags & required) == required &&
        (flags & forbidden) == 0) {
      *out_index = i;
      return true;
    }
  }
  return false;
}

//
// Context
//

LEAN_EXPORT lean_obj_res glean_vk_context_create(lean_obj_arg world) {
  (void)world;
  ensure_classes();

  GleanVkContext *ctx = calloc(1, sizeof(GleanVkContext));
  if (!ctx) return io_error("vulkan: out of memory allocating context");

  ctx->compiler = shaderc_compiler_initialize();
  if (!ctx->compiler) {
    free(ctx);
    return io_error("vulkan: shaderc_compiler_initialize failed");
  }
  ctx->compile_options = shaderc_compile_options_initialize();
  if (!ctx->compile_options) {
    ctx_finalize(ctx);
    return io_error("vulkan: shaderc_compile_options_initialize failed");
  }
  shaderc_compile_options_set_target_env(
      ctx->compile_options, shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_2);
  shaderc_compile_options_set_target_spirv(
      ctx->compile_options, shaderc_spirv_version_1_5);

  VkApplicationInfo app = {
    .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
    .pApplicationName = "glean",
    .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
    .pEngineName = "glean",
    .engineVersion = VK_MAKE_VERSION(0, 1, 0),
    .apiVersion = VK_API_VERSION_1_2,
  };
  VkInstanceCreateInfo inst_info = {
    .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    .pApplicationInfo = &app,
  };
  VkResult res = vkCreateInstance(&inst_info, NULL, &ctx->instance);
  if (res != VK_SUCCESS) {
    ctx_finalize(ctx);
    return vk_error("vkCreateInstance", res);
  }

  uint32_t dev_count = 0;
  res = vkEnumeratePhysicalDevices(ctx->instance, &dev_count, NULL);
  if (res != VK_SUCCESS || dev_count == 0) {
    ctx_finalize(ctx);
    return io_error("vulkan: no physical devices found");
  }
  VkPhysicalDevice *devs = calloc(dev_count, sizeof(VkPhysicalDevice));
  if (!devs) {
    ctx_finalize(ctx);
    return io_error("vulkan: out of memory enumerating devices");
  }
  vkEnumeratePhysicalDevices(ctx->instance, &dev_count, devs);

  int best_score = -1;
  for (uint32_t i = 0; i < dev_count; i++) {
    uint32_t fam = 0;
    if (!find_compute_queue_family(devs[i], &fam)) continue;
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(devs[i], &props);
    int score = device_priority(props.deviceType);
    if (score > best_score) {
      best_score = score;
      ctx->physical_device = devs[i];
      ctx->queue_family = fam;
      snprintf(ctx->device_name, sizeof(ctx->device_name), "%s", props.deviceName);
    }
  }
  free(devs);

  if (best_score < 0) {
    ctx_finalize(ctx);
    return io_error("vulkan: no compute-capable physical device found");
  }

  VkPhysicalDeviceVulkan11Features supported_11 = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
  };
  VkPhysicalDeviceVulkan12Features supported_12 = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
    .pNext = &supported_11,
  };
  VkPhysicalDeviceFeatures2 supported_f2 = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
    .pNext = &supported_12,
  };
  vkGetPhysicalDeviceFeatures2(ctx->physical_device, &supported_f2);

  VkPhysicalDeviceFeatures enabled_features = {
    .shaderInt16 = supported_f2.features.shaderInt16,
  };
  VkPhysicalDeviceVulkan11Features enabled_11 = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
    .storageBuffer16BitAccess = supported_11.storageBuffer16BitAccess,
  };
  VkPhysicalDeviceVulkan12Features enabled_12 = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
    .pNext = &enabled_11,
    .shaderFloat16 = supported_12.shaderFloat16,
  };

  float priority = 1.0f;
  VkDeviceQueueCreateInfo queue_info = {
    .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    .queueFamilyIndex = ctx->queue_family,
    .queueCount = 1,
    .pQueuePriorities = &priority,
  };
  VkDeviceCreateInfo dev_info = {
    .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    .pNext = &enabled_12,
    .queueCreateInfoCount = 1,
    .pQueueCreateInfos = &queue_info,
    .pEnabledFeatures = &enabled_features,
  };
  res = vkCreateDevice(ctx->physical_device, &dev_info, NULL, &ctx->device);
  if (res != VK_SUCCESS) {
    ctx_finalize(ctx);
    return vk_error("vkCreateDevice", res);
  }
  vkGetDeviceQueue(ctx->device, ctx->queue_family, 0, &ctx->queue);

  VkCommandPoolCreateInfo pool_info = {
    .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    .queueFamilyIndex = ctx->queue_family,
  };
  res = vkCreateCommandPool(ctx->device, &pool_info, NULL, &ctx->command_pool);
  if (res != VK_SUCCESS) {
    ctx_finalize(ctx);
    return vk_error("vkCreateCommandPool", res);
  }

  VkFenceCreateInfo fence_info = {
    .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
  };
  res = vkCreateFence(ctx->device, &fence_info, NULL, &ctx->fence);
  if (res != VK_SUCCESS) {
    ctx_finalize(ctx);
    return vk_error("vkCreateFence", res);
  }

  return lean_io_result_mk_ok(lean_alloc_external(g_ctx_class, ctx));
}

LEAN_EXPORT lean_obj_res glean_vk_context_device_name(
    b_lean_obj_arg ctx_obj, lean_obj_arg world) {
  (void)world;
  GleanVkContext *ctx = (GleanVkContext *)lean_get_external_data(ctx_obj);
  return lean_io_result_mk_ok(lean_mk_string(ctx->device_name));
}

//
// Memory-mapped Buffer
//

static lean_obj_res alloc_buffer_impl(
    b_lean_obj_arg ctx_obj, size_t byte_size, bool device_only) {
  GleanVkContext *ctx = (GleanVkContext *)lean_get_external_data(ctx_obj);

  GleanVkBuffer *buf = calloc(1, sizeof(GleanVkBuffer));
  if (!buf) return io_error("vulkan: out of memory allocating buffer struct");
  buf->ctx_obj = ctx_obj;
  lean_inc(ctx_obj);
  buf->ctx = ctx;
  buf->byte_size = byte_size;

  VkDeviceSize alloc_size = byte_size == 0 ? 4 : (VkDeviceSize)byte_size;
  VkBufferCreateInfo buf_info = {
    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    .size = alloc_size,
    .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
  };
  VkResult res = vkCreateBuffer(ctx->device, &buf_info, NULL, &buf->buffer);
  if (res != VK_SUCCESS) {
    buf_finalize(buf);
    return vk_error("vkCreateBuffer", res);
  }

  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(ctx->device, buf->buffer, &req);
  uint32_t mem_type = 0;
  VkMemoryPropertyFlags host_flags =
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  if (device_only) {
    // Prefer pure DEVICE_LOCAL VRAM (avoiding small host-visible BAR heaps), then any DEVICE_LOCAL.
    if (!find_memory_type(ctx->physical_device, req.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, &mem_type) &&
        !find_memory_type(ctx->physical_device, req.memoryTypeBits,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &mem_type) &&
        !find_memory_type(ctx->physical_device, req.memoryTypeBits, host_flags, 0, &mem_type)) {
      buf_finalize(buf);
      return io_error("vulkan: no suitable memory type for device buffer");
    }
  } else {
    if (!find_memory_type(ctx->physical_device, req.memoryTypeBits, host_flags, 0, &mem_type)) {
      buf_finalize(buf);
      return io_error("vulkan: no HOST_VISIBLE | HOST_COHERENT memory type");
    }
  }

  VkMemoryAllocateInfo alloc_info = {
    .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    .allocationSize = req.size,
    .memoryTypeIndex = mem_type,
  };
  res = vkAllocateMemory(ctx->device, &alloc_info, NULL, &buf->memory);
  if (res != VK_SUCCESS) {
    buf_finalize(buf);
    return vk_error("vkAllocateMemory", res);
  }

  res = vkBindBufferMemory(ctx->device, buf->buffer, buf->memory, 0);
  if (res != VK_SUCCESS) {
    buf_finalize(buf);
    return vk_error("vkBindBufferMemory", res);
  }

  if (!device_only) {
    res = vkMapMemory(ctx->device, buf->memory, 0, alloc_size, 0, &buf->mapped);
    if (res != VK_SUCCESS) {
      buf_finalize(buf);
      return vk_error("vkMapMemory", res);
    }
  }

  return lean_io_result_mk_ok(lean_alloc_external(g_buf_class, buf));
}

LEAN_EXPORT lean_obj_res glean_vk_buffer_alloc(
    b_lean_obj_arg ctx_obj, size_t byte_size, lean_obj_arg world) {
  (void)world;
  return alloc_buffer_impl(ctx_obj, byte_size, false);
}

LEAN_EXPORT lean_obj_res glean_vk_buffer_alloc_device(
    b_lean_obj_arg ctx_obj, size_t byte_size, lean_obj_arg world) {
  (void)world;
  return alloc_buffer_impl(ctx_obj, byte_size, true);
}

LEAN_EXPORT size_t glean_vk_buffer_byte_size(b_lean_obj_arg buf_obj) {
  GleanVkBuffer *buf = (GleanVkBuffer *)lean_get_external_data(buf_obj);
  return buf->byte_size;
}

LEAN_EXPORT lean_obj_res glean_vk_buffer_write_bytes(
    b_lean_obj_arg buf_obj, b_lean_obj_arg bytes, lean_obj_arg world) {
  (void)world;
  GleanVkBuffer *buf = (GleanVkBuffer *)lean_get_external_data(buf_obj);
  if (!buf->mapped) return io_error("vulkan: buffer is device-local (not host-mapped)");
  size_t n = lean_sarray_size(bytes);
  if (n != buf->byte_size)
    return io_error("vulkan: writeBytes size mismatch");
  if (n > 0)
    memcpy(buf->mapped, lean_sarray_cptr(bytes), n);
  return lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res glean_vk_buffer_read_bytes(
    b_lean_obj_arg buf_obj, lean_obj_arg world) {
  (void)world;
  GleanVkBuffer *buf = (GleanVkBuffer *)lean_get_external_data(buf_obj);
  if (!buf->mapped) return io_error("vulkan: buffer is device-local (not host-mapped)");
  lean_obj_res out = lean_alloc_sarray(1, buf->byte_size, buf->byte_size);
  if (buf->byte_size > 0)
    memcpy(lean_sarray_cptr(out), buf->mapped, buf->byte_size);
  return lean_io_result_mk_ok(out);
}

LEAN_EXPORT lean_obj_res glean_vk_buffer_write_f32(
    b_lean_obj_arg buf_obj, b_lean_obj_arg arr, lean_obj_arg world) {
  (void)world;
  GleanVkBuffer *buf = (GleanVkBuffer *)lean_get_external_data(buf_obj);
  if (!buf->mapped) return io_error("vulkan: buffer is device-local (not host-mapped)");
  size_t count = lean_array_size(arr);
  if (count * sizeof(float) != buf->byte_size)
    return io_error("vulkan: writeFloat32 size mismatch");
  float *dst = (float *)buf->mapped;
  for (size_t i = 0; i < count; i++) {
    dst[i] = lean_unbox_float32(lean_array_get_core(arr, i));
  }
  return lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res glean_vk_buffer_read_f32(
    b_lean_obj_arg buf_obj, size_t count, lean_obj_arg world) {
  (void)world;
  GleanVkBuffer *buf = (GleanVkBuffer *)lean_get_external_data(buf_obj);
  if (!buf->mapped) return io_error("vulkan: buffer is device-local (not host-mapped)");
  if (count * sizeof(float) != buf->byte_size)
    return io_error("vulkan: readFloat32 size mismatch");
  lean_obj_res out = lean_alloc_array(count, count);
  const float *src = (const float *)buf->mapped;
  for (size_t i = 0; i < count; i++) {
    lean_array_set_core(out, i, lean_box_float32(src[i]));
  }
  return lean_io_result_mk_ok(out);
}

LEAN_EXPORT lean_obj_res glean_vk_buffer_write_u32(
    b_lean_obj_arg buf_obj, b_lean_obj_arg arr, lean_obj_arg world) {
  (void)world;
  GleanVkBuffer *buf = (GleanVkBuffer *)lean_get_external_data(buf_obj);
  if (!buf->mapped) return io_error("vulkan: buffer is device-local (not host-mapped)");
  size_t count = lean_array_size(arr);
  if (count * sizeof(uint32_t) != buf->byte_size)
    return io_error("vulkan: writeUInt32 size mismatch");
  uint32_t *dst = (uint32_t *)buf->mapped;
  for (size_t i = 0; i < count; i++) {
    dst[i] = lean_unbox_uint32(lean_array_get_core(arr, i));
  }
  return lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res glean_vk_buffer_read_u32(
    b_lean_obj_arg buf_obj, size_t count, lean_obj_arg world) {
  (void)world;
  GleanVkBuffer *buf = (GleanVkBuffer *)lean_get_external_data(buf_obj);
  if (!buf->mapped) return io_error("vulkan: buffer is device-local (not host-mapped)");
  if (count * sizeof(uint32_t) != buf->byte_size)
    return io_error("vulkan: readUInt32 size mismatch");
  lean_obj_res out = lean_alloc_array(count, count);
  const uint32_t *src = (const uint32_t *)buf->mapped;
  for (size_t i = 0; i < count; i++) {
    lean_array_set_core(out, i, lean_box_uint32(src[i]));
  }
  return lean_io_result_mk_ok(out);
}

LEAN_EXPORT lean_obj_res glean_vk_buffer_write_u16(
    b_lean_obj_arg buf_obj, b_lean_obj_arg arr, lean_obj_arg world) {
  (void)world;
  GleanVkBuffer *buf = (GleanVkBuffer *)lean_get_external_data(buf_obj);
  if (!buf->mapped) return io_error("vulkan: buffer is device-local (not host-mapped)");
  size_t count = lean_array_size(arr);
  if (count * sizeof(uint16_t) != buf->byte_size)
    return io_error("vulkan: writeUInt16 size mismatch");
  uint16_t *dst = (uint16_t *)buf->mapped;
  for (size_t i = 0; i < count; i++) {
    dst[i] = (uint16_t)lean_unbox(lean_array_get_core(arr, i));
  }
  return lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res glean_vk_buffer_read_u16(
    b_lean_obj_arg buf_obj, size_t count, lean_obj_arg world) {
  (void)world;
  GleanVkBuffer *buf = (GleanVkBuffer *)lean_get_external_data(buf_obj);
  if (!buf->mapped) return io_error("vulkan: buffer is device-local (not host-mapped)");
  if (count * sizeof(uint16_t) != buf->byte_size)
    return io_error("vulkan: readUInt16 size mismatch");
  lean_obj_res out = lean_alloc_array(count, count);
  const uint16_t *src = (const uint16_t *)buf->mapped;
  for (size_t i = 0; i < count; i++) {
    lean_array_set_core(out, i, lean_box((size_t)src[i]));
  }
  return lean_io_result_mk_ok(out);
}

//
// Explicit Compute Graph (build once, dispatch many times)
//

LEAN_EXPORT lean_obj_res glean_vk_graph_builder_new(
    b_lean_obj_arg ctx_obj, lean_obj_arg world) {
  (void)world;
  GleanVkContext *ctx = (GleanVkContext *)lean_get_external_data(ctx_obj);
  GleanVkGraphBuilder *gb = calloc(1, sizeof(GleanVkGraphBuilder));
  if (!gb) return io_error("vulkan: out of memory allocating graph builder");
  gb->ctx_obj = ctx_obj;
  lean_inc(ctx_obj);
  gb->ctx = ctx;
  return lean_io_result_mk_ok(lean_alloc_external(g_builder_class, gb));
}

LEAN_EXPORT lean_obj_res glean_vk_graph_builder_add_dispatch(
    b_lean_obj_arg gb_obj,
    b_lean_obj_arg glsl_str,
    b_lean_obj_arg buffers_arr,
    uint32_t groups_x,
    uint32_t groups_y,
    uint32_t groups_z,
    lean_obj_arg world) {
  (void)world;
  GleanVkGraphBuilder *gb = (GleanVkGraphBuilder *)lean_get_external_data(gb_obj);
  if (gb->finalized)
    return io_error("vulkan: graph builder already finalized");

  size_t num_buffers = lean_array_size(buffers_arr);
  if (num_buffers == 0)
    return io_error("vulkan: dispatch requires at least one bound buffer");
  if (groups_x == 0 || groups_y == 0 || groups_z == 0)
    return lean_io_result_mk_ok(lean_box(0));

  GleanVkContext *ctx = gb->ctx;
  const char *glsl = lean_string_cstr(glsl_str);
  size_t glsl_len = lean_string_size(glsl_str) - 1;

  shaderc_compilation_result_t spv = shaderc_compile_into_spv(
      ctx->compiler, glsl, glsl_len, shaderc_compute_shader,
      "glean.comp", "main", ctx->compile_options);
  if (shaderc_result_get_compilation_status(spv) != shaderc_compilation_status_success) {
    const char *err = shaderc_result_get_error_message(spv);
    lean_obj_res ret = io_error(err ? err : "vulkan: GLSL compilation failed");
    shaderc_result_release(spv);
    return ret;
  }

  GleanVkDispatchNode node;
  memset(&node, 0, sizeof(node));
  node.groups_x = groups_x;
  node.groups_y = groups_y;
  node.groups_z = groups_z;

  VkShaderModuleCreateInfo sm_info = {
    .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
    .codeSize = shaderc_result_get_length(spv),
    .pCode = (const uint32_t *)shaderc_result_get_bytes(spv),
  };
  VkResult res = vkCreateShaderModule(ctx->device, &sm_info, NULL, &node.shader);
  shaderc_result_release(spv);
  if (res != VK_SUCCESS) return vk_error("vkCreateShaderModule", res);

  VkDescriptorSetLayoutBinding *bindings =
      calloc(num_buffers, sizeof(VkDescriptorSetLayoutBinding));
  VkDescriptorBufferInfo *buf_infos =
      calloc(num_buffers, sizeof(VkDescriptorBufferInfo));
  VkWriteDescriptorSet *writes =
      calloc(num_buffers, sizeof(VkWriteDescriptorSet));
  node.buffer_objs = calloc(num_buffers, sizeof(lean_object *));
  if (!bindings || !buf_infos || !writes || !node.buffer_objs) {
    free(bindings);
    free(buf_infos);
    free(writes);
    destroy_node(ctx->device, &node);
    return io_error("vulkan: out of memory allocating descriptor bindings");
  }

  for (size_t i = 0; i < num_buffers; i++) {
    lean_object *b_obj = lean_array_get_core(buffers_arr, i);
    lean_inc(b_obj);
    node.buffer_objs[i] = b_obj;
    node.num_buffers = i + 1;
    GleanVkBuffer *b = (GleanVkBuffer *)lean_get_external_data(b_obj);

    bindings[i] = (VkDescriptorSetLayoutBinding){
      .binding = (uint32_t)i,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    buf_infos[i] = (VkDescriptorBufferInfo){
      .buffer = b->buffer,
      .offset = 0,
      .range = VK_WHOLE_SIZE,
    };
  }

  VkDescriptorSetLayoutCreateInfo dsl_info = {
    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
    .bindingCount = (uint32_t)num_buffers,
    .pBindings = bindings,
  };
  res = vkCreateDescriptorSetLayout(ctx->device, &dsl_info, NULL, &node.desc_layout);
  free(bindings);
  if (res != VK_SUCCESS) {
    free(buf_infos);
    free(writes);
    destroy_node(ctx->device, &node);
    return vk_error("vkCreateDescriptorSetLayout", res);
  }

  VkPipelineLayoutCreateInfo pl_info = {
    .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    .setLayoutCount = 1,
    .pSetLayouts = &node.desc_layout,
  };
  res = vkCreatePipelineLayout(ctx->device, &pl_info, NULL, &node.pipe_layout);
  if (res != VK_SUCCESS) {
    free(buf_infos);
    free(writes);
    destroy_node(ctx->device, &node);
    return vk_error("vkCreatePipelineLayout", res);
  }

  VkComputePipelineCreateInfo pipe_info = {
    .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    .stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_COMPUTE_BIT,
      .module = node.shader,
      .pName = "main",
    },
    .layout = node.pipe_layout,
  };
  res = vkCreateComputePipelines(
      ctx->device, VK_NULL_HANDLE, 1, &pipe_info, NULL, &node.pipeline);
  if (res != VK_SUCCESS) {
    free(buf_infos);
    free(writes);
    destroy_node(ctx->device, &node);
    return vk_error("vkCreateComputePipelines", res);
  }

  VkDescriptorPoolSize pool_size = {
    .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    .descriptorCount = (uint32_t)num_buffers,
  };
  VkDescriptorPoolCreateInfo dp_info = {
    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    .maxSets = 1,
    .poolSizeCount = 1,
    .pPoolSizes = &pool_size,
  };
  res = vkCreateDescriptorPool(ctx->device, &dp_info, NULL, &node.desc_pool);
  if (res != VK_SUCCESS) {
    free(buf_infos);
    free(writes);
    destroy_node(ctx->device, &node);
    return vk_error("vkCreateDescriptorPool", res);
  }

  VkDescriptorSetAllocateInfo ds_alloc = {
    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    .descriptorPool = node.desc_pool,
    .descriptorSetCount = 1,
    .pSetLayouts = &node.desc_layout,
  };
  res = vkAllocateDescriptorSets(ctx->device, &ds_alloc, &node.desc_set);
  if (res != VK_SUCCESS) {
    free(buf_infos);
    free(writes);
    destroy_node(ctx->device, &node);
    return vk_error("vkAllocateDescriptorSets", res);
  }

  for (size_t i = 0; i < num_buffers; i++) {
    writes[i] = (VkWriteDescriptorSet){
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = node.desc_set,
      .dstBinding = (uint32_t)i,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &buf_infos[i],
    };
  }
  vkUpdateDescriptorSets(ctx->device, (uint32_t)num_buffers, writes, 0, NULL);
  free(buf_infos);
  free(writes);

  if (gb->num_nodes == gb->capacity) {
    size_t next_cap = gb->capacity == 0 ? 16 : gb->capacity * 2;
    GleanVkDispatchNode *grown = realloc(gb->nodes, next_cap * sizeof(GleanVkDispatchNode));
    if (!grown) {
      destroy_node(ctx->device, &node);
      return io_error("vulkan: out of memory growing graph");
    }
    gb->nodes = grown;
    gb->capacity = next_cap;
  }
  gb->nodes[gb->num_nodes++] = node;
  return lean_io_result_mk_ok(lean_box(0));
}

LEAN_EXPORT lean_obj_res glean_vk_graph_builder_finalize(
    b_lean_obj_arg gb_obj, lean_obj_arg world) {
  (void)world;
  GleanVkGraphBuilder *gb = (GleanVkGraphBuilder *)lean_get_external_data(gb_obj);
  if (gb->finalized)
    return io_error("vulkan: graph builder already finalized");

  GleanVkContext *ctx = gb->ctx;
  VkCommandBuffer cmd = VK_NULL_HANDLE;

  if (gb->num_nodes > 0) {
    VkCommandBufferAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = ctx->command_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
    };
    VkResult res = vkAllocateCommandBuffers(ctx->device, &alloc, &cmd);
    if (res != VK_SUCCESS) return vk_error("vkAllocateCommandBuffers", res);

    VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    };
    res = vkBeginCommandBuffer(cmd, &begin);
    if (res != VK_SUCCESS) {
      vkFreeCommandBuffers(ctx->device, ctx->command_pool, 1, &cmd);
      return vk_error("vkBeginCommandBuffer", res);
    }

    VkMemoryBarrier compute_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
    };
    for (size_t i = 0; i < gb->num_nodes; i++) {
      GleanVkDispatchNode *n = &gb->nodes[i];
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, n->pipeline);
      vkCmdBindDescriptorSets(
          cmd, VK_PIPELINE_BIND_POINT_COMPUTE, n->pipe_layout,
          0, 1, &n->desc_set, 0, NULL);
      vkCmdDispatch(cmd, n->groups_x, n->groups_y, n->groups_z);
      if (i + 1 < gb->num_nodes) {
        vkCmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &compute_barrier, 0, NULL, 0, NULL);
      }
    }

    VkMemoryBarrier host_barrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT,
        0, 1, &host_barrier, 0, NULL, 0, NULL);

    res = vkEndCommandBuffer(cmd);
    if (res != VK_SUCCESS) {
      vkFreeCommandBuffers(ctx->device, ctx->command_pool, 1, &cmd);
      return vk_error("vkEndCommandBuffer", res);
    }
  }

  GleanVkGraph *g = calloc(1, sizeof(GleanVkGraph));
  if (!g) {
    if (cmd != VK_NULL_HANDLE)
      vkFreeCommandBuffers(ctx->device, ctx->command_pool, 1, &cmd);
    return io_error("vulkan: out of memory allocating graph");
  }
  g->ctx_obj = gb->ctx_obj;
  lean_inc(g->ctx_obj);
  g->ctx = ctx;
  g->nodes = gb->nodes;
  g->num_nodes = gb->num_nodes;
  g->cmd = cmd;

  gb->nodes = NULL;
  gb->num_nodes = 0;
  gb->capacity = 0;
  gb->finalized = true;

  return lean_io_result_mk_ok(lean_alloc_external(g_graph_class, g));
}

LEAN_EXPORT lean_obj_res glean_vk_graph_dispatch(
    b_lean_obj_arg g_obj, lean_obj_arg world) {
  (void)world;
  GleanVkGraph *g = (GleanVkGraph *)lean_get_external_data(g_obj);
  if (g->cmd == VK_NULL_HANDLE)
    return lean_io_result_mk_ok(lean_box(0));

  GleanVkContext *ctx = g->ctx;
  VkResult res = vkResetFences(ctx->device, 1, &ctx->fence);
  if (res != VK_SUCCESS) return vk_error("vkResetFences", res);

  VkSubmitInfo submit = {
    .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
    .commandBufferCount = 1,
    .pCommandBuffers = &g->cmd,
  };
  res = vkQueueSubmit(ctx->queue, 1, &submit, ctx->fence);
  if (res != VK_SUCCESS) return vk_error("vkQueueSubmit", res);

  res = vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX);
  if (res != VK_SUCCESS) return vk_error("vkWaitForFences", res);

  return lean_io_result_mk_ok(lean_box(0));
}
