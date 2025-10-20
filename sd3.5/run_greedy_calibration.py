### This script performs a greedy search to find an optimal compression plan for SD3.

import argparse
import time
import json
import torch
import lpips
import numpy as np
from PIL import Image
from safetensors import safe_open

# Import all necessary classes from your existing files
from sd3_impls import BaseModel, CFGDenoiser, SDVAE, SD3LatentFormat
from other_impls import SD3Tokenizer, SDClipModel, SDXLClipG, T5XXLModel

# Suppress verbose warnings from other modules if necessary
import logging
logging.basicConfig(level=logging.ERROR)

# --- GLOBAL INITIALIZATION ---
# Initialize the LPIPS model once and place it on the GPU.
# This metric is used to compare image similarity from a human perception perspective.
print("Initializing LPIPS metric for quality evaluation...")
LPIPS_METRIC = lpips.LPIPS(net='vgg').cuda()
print("LPIPS metric initialized.")


def load_all_models(model_path, vae_path=None, model_folder="models", text_encoder_device="cuda"):
    """
    Encapsulates the model loading logic from the inference script.
    This function loads the main SD3 model, VAE, and all three text encoders.
    """
    print("Loading all models...")
    
    # 1. Main SD3 Model (MMDiTX wrapped in BaseModel)
    print(f"  Loading SD3 model from: {model_path}")
    sd3_file = safe_open(model_path, framework="pt", device="cpu")
    # Using shift=1.0 as a safe default for calibration
    model = BaseModel(file=sd3_file, shift=1.0, device="cuda", dtype=torch.float16)
    model.load_state_dict({k: sd3_file.get_tensor(k) for k in sd3_file.keys() if k.startswith("model.")})
    model.eval().cuda()
    print("  SD3 model loaded.")

    # 2. VAE
    vae_model_path = vae_path or model_path
    print(f"  Loading VAE from: {vae_model_path}")
    vae_file = safe_open(vae_model_path, framework="pt", device="cpu")
    vae = SDVAE(dtype=torch.float16)
    vae_prefix = "first_stage_model." if any(k.startswith("first_stage_model.") for k in vae_file.keys()) else ""
    vae.load_state_dict({k.replace(vae_prefix, ""): vae_file.get_tensor(k) for k in vae_file.keys() if k.startswith(vae_prefix)})
    vae.eval().cuda()
    print("  VAE loaded.")

    # 3. Text Encoders
    print("  Loading text encoders...")
    tokenizer = SD3Tokenizer()
    
    # For efficiency, we can move text encoders to GPU as they are used frequently
    clip_l_file = safe_open(f"{model_folder}/clip_l.safetensors", framework="pt", device=text_encoder_device)
    clip_l = SDClipModel(layer="hidden", layer_idx=-2, device=text_encoder_device, dtype=torch.float32, textmodel_json_config={"hidden_size": 768, "intermediate_size": 3072, "num_attention_heads": 12, "num_hidden_layers": 12})
    clip_l.load_state_dict({k: clip_l_file.get_tensor(k) for k in clip_l_file.keys()})
    
    clip_g_file = safe_open(f"{model_folder}/clip_g.safetensors", framework="pt", device=text_encoder_device)
    clip_g = SDXLClipG({"hidden_size": 1280, "intermediate_size": 5120, "num_attention_heads": 20, "num_hidden_layers": 32}, device=text_encoder_device, dtype=torch.float32)
    clip_g.load_state_dict({k: clip_g_file.get_tensor(k) for k in clip_g_file.keys()})
    
    t5_file = safe_open(f"{model_folder}/t5xxl.safetensors", framework="pt", device=text_encoder_device)
    t5xxl = T5XXLModel({"d_ff": 10240, "d_model": 4096, "num_heads": 64, "num_layers": 24, "vocab_size": 32128}, device=text_encoder_device, dtype=torch.float32)
    t5xxl.load_state_dict({k: t5_file.get_tensor(k) for k in t5_file.keys()})
    
    text_encoders = (clip_l.to(text_encoder_device), clip_g.to(text_encoder_device))
    print("  Text encoders loaded.")
    
    print("All models loaded successfully.")
    return model, vae, tokenizer, text_encoders, t5xxl.to(text_encoder_device)


def run_inference(
    model, vae, tokenizer, text_encoders, t5xxl,
    prompt, seed, steps, cfg_scale, plan_to_use=None
):
    """
    Runs a single, complete inference pass and returns the final image tensor and time taken.
    This function consolidates the logic from the SD3Inferencer class.
    """
    start_time = time.time()
    torch.manual_seed(seed)
    
    # Set the model's plan and clear the cache for this run.
    model.diffusion_model.current_plan = plan_to_use
    model.diffusion_model.cache = {}

    # --- 1. Get Conditioning Tensors ---
    (pos_tok_l, pos_tok_g, pos_tok_t5) = tokenizer(prompt)
    (neg_tok_l, neg_tok_g, neg_tok_t5) = tokenizer("")

    pos_emb_l = text_encoders[0](pos_tok_l.to("cuda"))
    pos_emb_g = text_encoders[1](pos_tok_g.to("cuda"))
    pos_emb_t5 = t5xxl(pos_tok_t5.to("cuda"))
    neg_emb_l = text_encoders[0](neg_tok_l.to("cuda"))
    neg_emb_g = text_encoders[1](neg_tok_g.to("cuda"))
    neg_emb_t5 = t5xxl(neg_tok_t5.to("cuda"))

    pooled = torch.cat((pos_emb_g, pos_emb_t5), dim=-1)
    neg_pooled = torch.cat((neg_emb_g, neg_emb_t5), dim=-1)

    cond = {"c_crossattn": pos_emb_l, "y": pooled}
    uncond = {"c_crossattn": neg_emb_l, "y": neg_pooled}
    
    # --- 2. Sampler Setup ---
    latent_format = SD3LatentFormat()
    s_in = torch.ones([1], device="cuda")
    
    sigmas = model.model_sampling.sigmas[-(steps + 1) :].cuda()
    # Use a fixed latent shape for consistency during calibration
    x = torch.randn(
        [1, 16, 128, 128], generator=torch.manual_seed(seed)
    ).cuda() * sigmas[0]

    denoiser = CFGDenoiser(model)
    
    # --- 3. The Sampling Loop (Simplified Euler) ---
    for i in range(len(sigmas) - 1):
        # IMPORTANT: We update the model's internal step index before each denoise call.
        model.diffusion_model.step_index = i
        
        denoised = denoiser(x, sigmas[i] * s_in, cond, uncond, cfg_scale)
        
        # Euler method step
        dt = sigmas[i + 1] - sigmas[i]
        x = x + (x - denoised) / sigmas[i] * dt
    
    # --- 4. VAE Decode and Return ---
    x = latent_format.process_out(x)
    # The VAE expects float16 input
    image_tensor = vae.decode(x.half())
    
    end_time = time.time()
    
    return image_tensor, (end_time - start_time)


def calculate_fitness(
    model, vae, tokenizers, prompt, seed, steps, cfg_scale, plan_to_test, penalty_weight
):
    """
    Evaluates a given compression plan by comparing its output and speed against a baseline.
    Returns a single float value representing the plan's fitness.
    """
    text_encoders, t5xxl = tokenizers[1], tokenizers[2]
    
    # Generate baseline image with no compression
    baseline_image_tensor, baseline_time = run_inference(
        model, vae, tokenizers[0], text_encoders, t5xxl, 
        prompt, seed, steps, cfg_scale, plan_to_use=None
    )
    
    # Generate test image with the compression plan
    test_image_tensor, test_time = run_inference(
        model, vae, tokenizers[0], text_encoders, t5xxl, 
        prompt, seed, steps, cfg_scale, plan_to_use=plan_to_test
    )

    # --- Calculate Scores ---
    # Avoid division by zero
    if test_time < 1e-6: test_time = 1e-6
    speed_score = baseline_time / test_time
    
    # Calculate quality loss using LPIPS. The metric expects tensors in the [-1, 1] range.
    quality_loss = LPIPS_METRIC(baseline_image_tensor, test_image_tensor).item()
    
    # The final fitness score balances speed against quality. Higher is better.
    fitness = speed_score - (penalty_weight * quality_loss)
    
    print(f"    Speed: {speed_score:.2f}x | Quality Loss (LPIPS): {quality_loss:.4f} | Fitness: {fitness:.2f}")
    
    return fitness

# --- Main Execution Block ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Greedy Calibration Script for SD3 Compression")
    parser.add_argument("--model", type=str, default="models/sd3_medium.safetensors", help="Path to the main SD3 model file.")
    parser.add_argument("--prompt", type=str, default="a photo of a cat", help="The prompt to use for calibration.")
    parser.add_argument("--seed", type=int, default=42, help="The random seed for generation.")
    parser.add_argument("--steps", type=int, default=28, help="Number of inference steps.")
    parser.add_argument("--cfg", type=float, default=4.5, help="CFG scale for inference.")
    parser.add_argument("--penalty", type=float, default=100.0, help="Weight of the quality loss penalty in the fitness function.")
    args = parser.parse_args()

    # --- 1. Load All Models ---
    model, vae, tokenizer, text_encoders, t5xxl = load_all_models(args.model)
    all_tokenizers = (tokenizer, text_encoders, t5xxl)

    # --- 2. Initialize the Plan ---
    NUM_TIMESTEPS = args.steps
    # The number of strategies is now per DismantledBlock, not per JointBlock
    NUM_LAYERS = model.diffusion_model.joint_blocks.__len__() * 2
    NUM_STRATEGIES = 8
    
    # Initialize plan with Level 7 (full computation) as the default.
    discovered_plan = [[7 for _ in range(NUM_TIMESTEPS)] for _ in range(NUM_LAYERS)]

    print("\n--- Starting Greedy Calibration ---")
    print(f"Plan size: {NUM_LAYERS} JointBlocks, {NUM_TIMESTEPS} Timesteps")
    print(f"Calibration Prompt: '{args.prompt}'")
    print(f"Penalty Weight: {args.penalty}")

    # --- 3. The Greedy Search Loop ---
    # We iterate backwards through time, as later steps are more influential.
    # The last few steps are often too sensitive for compression, so we can skip them.
    for t in range(NUM_TIMESTEPS - 1, -1, -1):
        for i in range(NUM_LAYERS):
            best_strategy_for_this_step = 7
            best_fitness_score = -float('inf')

            print(f"\nCalibrating JointBlock {i}, Timestep {t}...")
            
            # For this specific (layer, timestep), test all 8 strategies
            for s in range(NUM_STRATEGIES):
                print(f"  Testing Strategy {s}...")
                
                # Create a temporary plan with this single change
                temp_plan = [row[:] for row in discovered_plan]
                temp_plan[i][t] = s
                
                # Evaluate the plan
                current_fitness = calculate_fitness(
                    model, vae, all_tokenizers, args.prompt, args.seed, 
                    args.steps, args.cfg, temp_plan, args.penalty
                )
                
                if current_fitness > best_fitness_score:
                    best_fitness_score = current_fitness
                    best_strategy_for_this_step = s

            # Lock in the best strategy we found for this specific step
            discovered_plan[i][t] = best_strategy_for_this_step
            print(f"==> Locked in Strategy {best_strategy_for_this_step} for JointBlock {i}, Timestep {t} (Fitness: {best_fitness_score:.2f})")

    # --- 4. Save the Final Plan ---
    output_filename = "greedy_plan.json"
    with open(output_filename, "w") as f:
        json.dump(discovered_plan, f, indent=4)
        
    print(f"\n--- Calibration Complete! ---")
    print(f"Optimal plan saved to '{output_filename}'")