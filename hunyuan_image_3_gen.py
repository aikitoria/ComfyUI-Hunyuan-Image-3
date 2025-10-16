import numpy as np
import gc
import random
import torch
from torch.cuda import Stream, Event
from transformers import AutoModelForCausalLM
from typing import Dict, Optional


class AsyncLayerPrefetcher:
    """
    High-performance async expert prefetching with double buffering for CPU-offloaded MoE transformers.

    Key optimizations:
    - Per-expert granularity: only non-resident experts use double buffering
    - Async H2D transfers using dedicated CUDA stream
    - Double buffering to overlap compute with memory transfers
    - Preallocated GPU buffers to avoid CUDA allocator thrashing
    """

    # Class-level cache for pinned CPU parameters (shared across instances)
    _pinned_params_cache = {}  # {model_id: cpu_params}
    _resident_expert_data_cache = {}  # {model_id: resident_expert_cpu_data}

    def __init__(self, model, device_map: Dict[str, str], num_layers: int = 32, prefetch_device: int = 0, resident_experts: int = 0, model_id: str = None):
        self.model = model
        self.device_map = device_map
        self.num_layers = num_layers
        self.device = torch.device(f"cuda:{prefetch_device}")
        self.resident_experts = resident_experts  # Experts 0 to resident_experts-1 stay on GPU
        self.model_id = model_id or id(model)  # Unique identifier for caching

        # Dedicated CUDA streams for async operations
        self.transfer_stream = Stream()
        self.compute_stream = torch.cuda.current_stream()

        # CUDA events for fine-grained synchronization - one per buffer for each direction
        self.transfer_ready_events = [Event(), Event()]  # Transfer complete events
        self.compute_done_events = [Event(), Event()]    # Compute complete events

        # Initialize compute_done_events as already signaled (buffers start unused)
        for event in self.compute_done_events:
            event.record()

        # Identify offloaded layers
        self.offloaded_layers = []
        for i in range(num_layers):
            layer_name = f"model.layers.{i}"
            if layer_name in device_map and device_map[layer_name] in ['cpu', 'disk']:
                self.offloaded_layers.append(i)

        print(f"AsyncLayerPrefetcher: Found {len(self.offloaded_layers)} offloaded layers")
        print(f"AsyncLayerPrefetcher: Resident experts per layer: 0-{resident_experts-1 if resident_experts > 0 else 'none'}")
        print(f"AsyncLayerPrefetcher: Buffered experts per layer: {resident_experts}-63")

        # GPU buffers: two slots for double buffering (indexed 0 and 1)
        self.gpu_buffers = [{}, {}]  # buffers[0] and buffers[1]
        self.current_buffer_idx = 0  # Which buffer index is currently being used

        # Track which buffer each layer is currently loaded into
        self.layer_buffer_map = {}  # {layer_idx: 0 or 1}

        # Store original CPU parameter references for all offloaded layers
        # This ensures we always copy from CPU, never from GPU
        self.cpu_params = {}  # {layer_idx: {param_name: cpu_tensor}}

        # Track resident expert parameters that we'll pin to GPU
        self.resident_expert_params = {}  # {layer_idx: {param_name: param}}
        self.resident_expert_cpu_data = {}  # {layer_idx: {param_name: cpu_tensor}} - saved for reloading

        # Preallocate both GPU buffer slots and save CPU params
        self._preallocate_buffers()

        # Hook tracking
        self.hooks = []
        self.enabled = False

    def _should_buffer_param(self, param_name: str) -> bool:
        """
        Determine if a parameter should participate in double buffering.
        Only experts >= resident_experts are buffered. Resident experts stay on GPU.
        """
        # Check if this is an expert parameter
        if 'mlp.experts.' not in param_name:
            # Non-expert parameters are always buffered
            return True

        # Extract expert number from parameter name like "mlp.experts.25.weight"
        parts = param_name.split('.')
        try:
            expert_idx = parts.index('experts')
            if expert_idx + 1 < len(parts):
                expert_num = int(parts[expert_idx + 1])
                # Buffer only if expert number >= resident_experts threshold
                return expert_num >= self.resident_experts
        except (ValueError, IndexError):
            pass

        # Default to buffering if we can't parse
        return True

    def _preallocate_buffers(self):
        """Preallocate GPU memory buffers to avoid allocator pressure during inference"""
        if not self.offloaded_layers:
            return

        # Sample first offloaded layer to get shape/dtype info
        first_layer_idx = self.offloaded_layers[0]
        layer = self.model.get_submodule(f"model.layers.{first_layer_idx}")

        # Allocate both buffers (only for buffered parameters)
        for buffer_idx in [0, 1]:
            for name, param in layer.named_parameters(recurse=True):
                if self._should_buffer_param(name):
                    self.gpu_buffers[buffer_idx][name] = torch.empty_like(
                        param.data,
                        device=self.device,
                        dtype=param.dtype,
                        memory_format=torch.preserve_format
                    )

        # Check if we have cached pinned parameters for this model
        cache_key = f"{self.model_id}_{self.resident_experts}"
        if cache_key in AsyncLayerPrefetcher._pinned_params_cache:
            print(f"Reusing cached pinned parameters for model")
            self.cpu_params = AsyncLayerPrefetcher._pinned_params_cache[cache_key]
            self.resident_expert_cpu_data = AsyncLayerPrefetcher._resident_expert_data_cache[cache_key]
        else:
            print(f"Pinning parameters for the first time (this will take ~1 minute)...")
            # Save CPU parameter references for all offloaded layers
            # Separate resident experts from buffered parameters
            for layer_idx in self.offloaded_layers:
                layer = self._get_layer_module(layer_idx)
                self.cpu_params[layer_idx] = {}
                self.resident_expert_params[layer_idx] = {}
                self.resident_expert_cpu_data[layer_idx] = {}

                for name, param in layer.named_parameters(recurse=True):
                    if self._should_buffer_param(name):
                        # Save CLONE of original CPU tensor for buffered params
                        # Clone first, then pin (clone might be faster than cloning pinned memory)
                        cloned = param.data.clone()
                        self.cpu_params[layer_idx][name] = cloned.pin_memory()
                    else:
                        # Track resident expert params (will be pinned to GPU on enable())
                        self.resident_expert_params[layer_idx][name] = param
                        # Save CPU data for reloading after eviction
                        self.resident_expert_cpu_data[layer_idx][name] = param.data.clone()

            # Cache the pinned parameters for future use
            AsyncLayerPrefetcher._pinned_params_cache[cache_key] = self.cpu_params
            AsyncLayerPrefetcher._resident_expert_data_cache[cache_key] = self.resident_expert_cpu_data
            print(f"Pinning complete and cached")

        # Always need to track resident expert param references (not cached, model-specific)
        for layer_idx in self.offloaded_layers:
            layer = self._get_layer_module(layer_idx)
            self.resident_expert_params[layer_idx] = {}
            for name, param in layer.named_parameters(recurse=True):
                if not self._should_buffer_param(name):
                    self.resident_expert_params[layer_idx][name] = param

        buffered_count = len(self.gpu_buffers[0])
        resident_count = sum(len(experts) for experts in self.resident_expert_params.values())
        print(f"Preallocated 2 GPU buffers with {buffered_count} buffered parameters each")
        print(f"Tracked {resident_count} resident expert parameters across {len(self.cpu_params)} layers")

    def _get_layer_module(self, layer_idx: int):
        """Get layer module by index"""
        return self.model.get_submodule(f"model.layers.{layer_idx}")

    def _copy_params_to_buffer(self, layer_idx: int, buffer_idx: int):
        """
        Async copy buffered layer parameters to preallocated GPU buffer.
        Uses non-blocking transfer from pinned memory in dedicated stream.
        ALWAYS copies from original CPU tensors, never from current param.data.
        Only copies parameters that should be buffered (non-resident experts).
        """
        buffer = self.gpu_buffers[buffer_idx]

        # CRITICAL: Wait for this specific buffer to be done with compute before overwriting
        # This prevents race where we overwrite buffer while previous layer is still computing
        self.transfer_stream.wait_event(self.compute_done_events[buffer_idx])
        cpu_params = self.cpu_params[layer_idx]

        # Use dedicated transfer stream for async H2D transfers from pinned memory
        with torch.cuda.stream(self.transfer_stream):
            for name, cpu_tensor in cpu_params.items():
                if name in buffer:
                    # Use non-blocking transfer for async overlap
                    buffer[name].copy_(cpu_tensor, non_blocking=True)
                else:
                    # Allocate new buffer if param wasn't in original structure
                    buffer[name] = cpu_tensor.to(self.device, non_blocking=True)

            # Record event when transfer completes for this buffer
            self.transfer_ready_events[buffer_idx].record(self.transfer_stream)

    def _swap_layer_to_gpu_buffer(self, layer_idx: int, buffer_idx: int):
        """
        Replace buffered layer parameters with GPU buffer contents.
        Waits for async transfer to complete, then swaps pointers.
        Only swaps buffered parameters; resident experts remain on GPU.
        """
        # Wait for transfer to complete for this specific buffer
        self.compute_stream.wait_event(self.transfer_ready_events[buffer_idx])

        layer = self._get_layer_module(layer_idx)
        buffer = self.gpu_buffers[buffer_idx]

        # Swap parameter data pointers to GPU buffer (only buffered params)
        for name, param in layer.named_parameters(recurse=True):
            # Only swap if it's in the buffer AND should be buffered
            if name in buffer and self._should_buffer_param(name):
                # Critical: directly modify the .data attribute
                param.data = buffer[name]

    def _prefetch_layer(self, layer_idx: int):
        """Initiate async prefetch of next layer into inactive buffer"""
        if layer_idx not in self.offloaded_layers:
            return

        # Toggle buffer index for the next layer (0 <-> 1)
        next_buffer_idx = 1 - self.current_buffer_idx

        # Start async transfer into the next buffer
        self._copy_params_to_buffer(layer_idx, next_buffer_idx)

        # Record which buffer this layer was loaded into
        self.layer_buffer_map[layer_idx] = next_buffer_idx

        # Update global buffer state for next prefetch
        self.current_buffer_idx = next_buffer_idx

    def _activate_prefetched_layer(self, layer_idx: int):
        """
        Swap prefetched layer into active computation.
        Syncs the transfer and swaps pointers.
        """
        if layer_idx not in self.offloaded_layers:
            return

        # Look up which buffer this specific layer was prefetched into
        target_buffer_idx = self.layer_buffer_map.get(layer_idx)
        if target_buffer_idx is None:
            print(f"WARNING: Layer {layer_idx} was never prefetched!")
            return

        # Swap to GPU buffer
        self._swap_layer_to_gpu_buffer(layer_idx, target_buffer_idx)


    def _create_layer_hook(self, layer_idx: int):
        """
        Create pre-hook and post-hook for a layer:
        - Pre: Activate this layer's prefetched weights (sync and swap)
        - Pre: Launch next layer's prefetch
        - Post: Record that this layer's buffer is now free (compute finished)

        This overlaps layer N's compute with layer N+1's transfer.
        """
        def pre_hook(module, input):
            # Activate this layer (sync transfer, swap pointers)
            self._activate_prefetched_layer(layer_idx)

            # Launch next layer's prefetch
            next_layer_idx = (layer_idx + 1) % self.num_layers
            if next_layer_idx in self.offloaded_layers:
                self._prefetch_layer(next_layer_idx)

        def post_hook(module, input, output):
            # Record that THIS layer's buffer is now done being used
            if layer_idx in self.offloaded_layers:
                buffer_idx = self.layer_buffer_map.get(layer_idx)
                if buffer_idx is not None:
                    self.compute_done_events[buffer_idx].record(self.compute_stream)
            return output

        return pre_hook, post_hook

    def enable(self):
        """Install forward hooks to enable async prefetching and pin resident experts to GPU"""
        if self.enabled:
            return

        # Pin resident experts to GPU permanently (load from saved CPU data)
        if self.resident_experts > 0:
            print(f"Pinning resident experts (0-{self.resident_experts-1}) to GPU...")
            pinned_count = 0
            for layer_idx in self.offloaded_layers:
                for name, param in self.resident_expert_params[layer_idx].items():
                    # Load from saved CPU data (in case we evicted previously)
                    cpu_data = self.resident_expert_cpu_data[layer_idx][name]
                    param.data = cpu_data.to(self.device, non_blocking=True)
                    pinned_count += 1
            torch.cuda.synchronize()
            print(f"Pinned {pinned_count} resident expert parameters to GPU")

        # Prefetch layer 0 before any computation starts
        if 0 in self.offloaded_layers:
            self._prefetch_layer(0)

        # Install hooks on all layers
        for layer_idx in range(self.num_layers):
            layer = self._get_layer_module(layer_idx)
            pre_hook, post_hook = self._create_layer_hook(layer_idx)

            # Register both pre-hook and post-hook
            self.hooks.append(layer.register_forward_pre_hook(pre_hook))
            self.hooks.append(layer.register_forward_hook(post_hook))

        self.enabled = True

    def disable(self):
        """Remove forward hooks and cleanup"""
        if not self.enabled:
            return

        # Remove all hooks
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

        # Synchronize streams
        self.transfer_stream.synchronize()

        self.enabled = False

    def evict_resident_experts(self):
        """
        Release GPU allocations for resident experts before VAE processing.
        Critical for avoiding OOM during VAE decode which needs substantial VRAM.
        The CPU data is preserved in resident_expert_cpu_data for next enable().
        """
        if self.resident_experts == 0:
            return

        print(f"Evicting resident experts to free VRAM for VAE...")
        evicted_count = 0
        for layer_idx in self.offloaded_layers:
            for name, param in self.resident_expert_params[layer_idx].items():
                # Just delete the GPU allocation - we have CPU copy saved
                # Point param.data to a dummy CPU tensor to release GPU memory
                param.data = torch.empty(0, dtype=param.dtype, device='cpu')
                evicted_count += 1

        torch.cuda.empty_cache()
        print(f"Evicted {evicted_count} resident expert parameters (GPU memory released)")

    def cleanup(self):
        """Free GPU buffer allocations"""
        self.disable()

        # Clear buffers
        for buffer in self.gpu_buffers:
            buffer.clear()

        # Force cleanup
        gc.collect()
        torch.cuda.empty_cache()

    def __enter__(self):
        """Context manager support"""
        self.enable()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager cleanup"""
        self.disable()
        return False


class HunyuanImage3:
    """ComfyUI node for generating images with Hunyuan Image 3.0"""
    
    # Use class variable to store the loaded model so it persists between method calls
    # This prevents the model from being unloaded and reserved RAM from being released
    model = None
    model_settings = None
    device_map = None
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "forceInput": True}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**32 - 1}),
                "use_dimensions": ("BOOLEAN", {"default": False, "tooltip": "If false, the model will choose the image dimensions, and the user-provided width and height will be ignored."}),
                "width": ("INT", {"default": 1024, "min": 0, "max": 4096}),
                "height": ("INT", {"default": 1024, "min": 0, "max": 4096}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 200, "tooltip": "If 0, it will use the model's default of 50."}),
                "guidance_scale": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "If 0, it will use the model's default of 7.5."}),
                "attn_implementation": ("STRING", {"multiline": False, "default": "sdpa", "tooltip": "Use sdpa. If FlashAttention is installed, you may try flash_attention_2."}),
                "moe_impl": ("STRING", {"multiline": False, "default": "eager", "tooltip": "Use eager. If FlashInfer is installed, you may try flashinfer."}),
                "weights_folder": ("STRING", {"multiline": False, "default": "./HunyuanImage-3", "tooltip": "The path to the Hunyuan Image 3.0 weights on disk."}),
                "use_offload": ("BOOLEAN", {"default": True, "tooltip": "If true, a custom device_map will be created. Otherwise, device_map will be auto."}),
                "disk_offload_layers": ("INT", {"default": 32, "min": 0, "max": 32, "tooltip": "The number of layers to offload from memory to disk. IMPORTANT: Read the README."}),
                "keep_model_in_memory": ("BOOLEAN", {"default": False, "tooltip": "If true, the model will be kept in memory between runs."}),
                "enable_async_prefetch": ("BOOLEAN", {"default": True, "tooltip": "Enable async layer prefetching with double buffering for offloaded layers. Overlaps H2D transfers with compute for lower latency."}),
                "resident_experts": ("INT", {"default": 0, "min": 0, "max": 64, "tooltip": "Number of experts (0-63) per layer to keep resident on GPU. Experts >= this number use double buffering. Higher values use more VRAM but reduce transfers."}),
            },
            "optional": {
                "device_map_overrides": ("STRING", {"multiline": False, "tooltip": "ADVANCED: Device map key=value overrides, comma-separated. e.g. \"model.layers.0=0,model.layers.1=1\"."}),
                "moe_drop_tokens": ("BOOLEAN", {"default": True, "tooltip": "Sets moe_drop_tokens=True on model loading."}),
            }
        }
    
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("Image",)
    FUNCTION = "generate"
    OUTPUT_NODE = True
    CATEGORY = "Image Generation"

    def generate(
        self,
        prompt: str,
        seed: int,
        use_dimensions: bool,
        width: int,
        height: int,
        steps: int,
        guidance_scale: float,
        attn_implementation: str,
        moe_impl: str,
        weights_folder: str,
        use_offload: bool,
        disk_offload_layers: int,
        keep_model_in_memory: bool,
        enable_async_prefetch: bool,
        resident_experts: int,
        device_map_overrides: str,
        moe_drop_tokens: bool,
    ):
        """Generate an image"""
        model_id = weights_folder

        # Load model
        # If the model is already loaded, but the settings have changed, unload the model.
        model_settings = self._model_settings_string(model_id, attn_implementation, moe_impl, use_offload, disk_offload_layers, device_map_overrides, moe_drop_tokens)
        if self.model is not None and self.model_settings != model_settings:
            self.model = None
            gc.collect()

        # Save the current model settings
        self.model_settings = model_settings

        # If the model is already loaded, use it. Otherwise, load it.
        if self.model is not None:
            model = self.model
            device_map = self.device_map
        else:
            model, device_map = self._load_model(model_id, attn_implementation, moe_impl, use_offload, disk_offload_layers, device_map_overrides, moe_drop_tokens, enable_async_prefetch)

        # If we are going to keep the model in memory, save it. Otherwise, make sure it's not saved.
        if keep_model_in_memory:
            self.model = model
            self.device_map = device_map
        else:
            self.model = None
            self.device_map = None

        # Set deterministic behavior for reproducibility
        # The model uses Python's random module for unconditional dropout decisions
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # Generate image
        image_kwargs = {'seed': seed}
        if steps > 0:
            image_kwargs['diff_infer_steps'] = steps
        if guidance_scale > 0.0:
            image_kwargs['diff_guidance_scale'] = guidance_scale
        if use_dimensions:
            image_kwargs["image_size"] = f"{height}x{width}"

        # Use async prefetching if enabled and offloading is active
        prefetcher = None
        original_vae_decode = None
        if enable_async_prefetch and use_offload and isinstance(device_map, dict):
            try:
                prefetcher = AsyncLayerPrefetcher(
                    model=model,
                    device_map=device_map,
                    num_layers=32,
                    prefetch_device=0,
                    resident_experts=resident_experts,
                    model_id=model_id  # Pass model_id for caching
                )

                # Hook VAE decode to evict resident experts just before VAE processing
                original_vae_decode = model.vae.decode
                def vae_decode_with_eviction(*args, **kwargs):
                    # Evict resident experts before VAE to free VRAM
                    if prefetcher is not None:
                        prefetcher.evict_resident_experts()
                    return original_vae_decode(*args, **kwargs)
                model.vae.decode = vae_decode_with_eviction

                prefetcher.enable()
                self._log("Async expert prefetching enabled")
            except Exception as e:
                self._log(f"Failed to enable async prefetch: {e}")
                prefetcher = None

        try:
            image = model.generate_image(prompt=prompt, stream=True, **image_kwargs)
        finally:
            # Restore original VAE decode
            if original_vae_decode is not None:
                model.vae.decode = original_vae_decode

            # Cleanup prefetcher
            if prefetcher is not None:
                prefetcher.cleanup()

        # Convert image from PIL format
        if image.mode == 'I':
            image = image.point(lambda i: i * (1 / 255))
        image = image.convert("RGB")
        image = np.array(image).astype(np.float32) / 255.0
        image = torch.from_numpy(image)[None,]

        return (image,)

    def _load_model(self, model_id, attn_implementation, moe_impl, use_offload, disk_offload_layers, device_map_overrides, moe_drop_tokens, enable_async_prefetch):
        if use_offload or device_map_overrides:
            device_map = {'vae': 0, 'vision_model': 'cpu', 'vision_aligner': 'cpu', 'timestep_emb': 'cpu', 'patch_embed': 'cpu', 'time_embed': 'cpu', 'final_layer': 'cpu', 'time_embed_2': 'cpu', 'model.wte': 'cpu', 'model.layers.0': 'cpu', 'model.layers.1': 'cpu', 'model.layers.2': 'cpu', 'model.layers.3': 'cpu', 'model.layers.4': 'cpu', 'model.layers.5': 'cpu', 'model.layers.6': 'cpu', 'model.layers.7': 'cpu', 'model.layers.8': 'cpu', 'model.layers.9': 'cpu', 'model.layers.10': 'cpu', 'model.layers.11': 'cpu', 'model.layers.12': 'cpu', 'model.layers.13': 'cpu', 'model.layers.14': 'cpu', 'model.layers.15': 'cpu', 'model.layers.16': 'cpu', 'model.layers.17': 'cpu', 'model.layers.18': 'cpu', 'model.layers.19': 'cpu', 'model.layers.20': 'cpu', 'model.layers.21': 'cpu', 'model.layers.22': 'cpu', 'model.layers.23': 'cpu', 'model.layers.24': 'cpu', 'model.layers.25': 'cpu', 'model.layers.26': 'cpu', 'model.layers.27': 'cpu', 'model.layers.28': 'cpu', 'model.layers.29': 'cpu', 'model.layers.30': 'cpu', 'model.layers.31': 'cpu', 'model.ln_f': 'cpu', 'lm_head': 'cpu'}

            if use_offload:
                top_layer_num = 31
                if disk_offload_layers > 0:
                    for i in range(disk_offload_layers):
                        layer_num = top_layer_num - i
                        device_map[f"model.layers.{layer_num}"] = "disk"

            if device_map_overrides:
                overrides = device_map_overrides.strip().split(',')
                for override in overrides:
                    split_override = override.strip().split('=')
                    if len(split_override) != 2:
                        raise 'device_map_overrides is invalid'
                    key = split_override[0]
                    value = split_override[-1]

                    # Support `0` as integer and `cuda:0` as string
                    try:
                        value = int(value)
                    except:
                        pass

                    device_map[key] = value
        else:
            device_map = 'auto'

        # Choose loading strategy based on whether async prefetch will be used
        if enable_async_prefetch and use_offload and isinstance(device_map, dict):
            # Load everything to CPU first, then manually place components
            # This avoids meta tensors and lets us manage layer placement ourselves
            model_kwargs = dict(
                attn_implementation=attn_implementation,
                trust_remote_code=True,
                device_map='cpu',
                torch_dtype="auto",
                moe_impl=moe_impl,
            )

            if moe_drop_tokens:
                model_kwargs['moe_drop_tokens'] = True

            self._log(f"Using model args (async prefetch mode): {model_kwargs}")

            model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
            model.load_tokenizer(model_id)

            # Manually place non-layer components on GPU
            self._log("Manually placing model components...")
            for component_name, target_device in device_map.items():
                try:
                    component = model.get_submodule(component_name)
                    # Move everything to GPU except model.layers.* (which prefetcher will manage)
                    if not component_name.startswith('model.layers.'):
                        component.to('cuda:0')
                        self._log(f"Moved {component_name} to GPU")
                except AttributeError:
                    self._log(f"Warning: Component {component_name} not found")
                    pass
        else:
            # Use HuggingFace Accelerate's built-in offloading
            model_kwargs = dict(
                attn_implementation=attn_implementation,
                trust_remote_code=True,
                device_map=device_map,
                torch_dtype="auto",
                moe_impl=moe_impl,
            )

            if moe_drop_tokens:
                model_kwargs['moe_drop_tokens'] = True

            self._log(f"Using model args (accelerate mode): {model_kwargs}")

            model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
            model.load_tokenizer(model_id)

        return model, device_map

    def _log(self, string):
        print(f"HunyuanImage3: {string}")

    def _model_settings_string(self, model_id, attn_implementation, moe_impl, use_offload, disk_offload_layers, device_map_overrides, moe_drop_tokens):
        return f"{model_id}-{attn_implementation}-{moe_impl}-{use_offload}-{disk_offload_layers}-{device_map_overrides}-{moe_drop_tokens}"

