import torch

def diagnose_hardware():
    print("--- GPU Diagnostic Check ---")
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    
    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        print(f"GPU Model: {gpu_name}")
        total_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"Total VRAM: {total_memory_gb:.2f} GB")
    else:
        print("WARNING: PyTorch is using the CPU. 3D MRI tensors will process extremely slowly.")

if __name__ == "__main__":
    diagnose_hardware()
