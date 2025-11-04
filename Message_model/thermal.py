import pynvml
import psutil
import time
import sys
import os

# --- Configuration ---
# Set your critical temperature limit in Celsius
CRITICAL_GPU_TEMP = 85
# ---------------------

def get_cpu_info():
    """Gets CPU load and temperature."""
    cpu_load = psutil.cpu_percent(interval=None)
    
    cpu_temp = "N/A"
    try:
        # psutil.sensors_temperatures() is the most common way
        # But it's not guaranteed to work on all systems (e.g., Windows)
        # It's most reliable on Linux with 'coretemp'
        temps = psutil.sensors_temperatures()
        
        if "coretemp" in temps:
            # Use the first core's temperature
            cpu_temp = temps['coretemp'][0].current
        elif "k10temp" in temps: # AMD
            cpu_temp = temps['k10temp'][0].current
        elif "cpu_thermal" in temps:
            cpu_temp = temps['cpu_thermal'][0].current
        else:
            # Try to find *any* temp
            for name, entries in temps.items():
                if entries:
                    cpu_temp = entries[0].current
                    break
        
        if cpu_temp != "N/A":
            cpu_temp = f"{cpu_temp:.1f}°C"

    except Exception as e:
        cpu_temp = f"N/A (Error: {e})"
        
    return cpu_load, cpu_temp

def clear_screen():
    """Clears the terminal screen."""
    os.system('cls' if os.name == 'nt' else 'clear')

def main():
    try:
        pynvml.nvmlInit()
        print("--- NVIDIA Monitoring Initialized ---")
        
        device_index = 0  # Assuming one GPU (index 0)
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        gpu_name = pynvml.nvmlDeviceGetName(handle)
        
        print(f"Monitoring GPU: {gpu_name.decode('utf-8')}")
        print("Press Ctrl+C to stop.\n")
        
        while True:
            # --- Get CPU Info ---
            cpu_load, cpu_temp = get_cpu_info()

            # --- Get GPU Info ---
            gpu_temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            gpu_util = pynvml.nvmlDeviceGetUtilizationRates(handle).gpu
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            mem_used = mem_info.used // (1024**2)
            mem_total = mem_info.total // (1024**2)
            
            try:
                # Note: nvmlDeviceGetFanSpeed() is often NOT_SUPPORTED on laptops
                # where the system BIOS controls the fan, not the GPU.
                fan_speed = pynvml.nvmlDeviceGetFanSpeed(handle)
                fan_speed_str = f"{fan_speed}%"
            except pynvml.NVMLError_NotSupported:
                fan_speed_str = "N/A (System Controlled)"
            except Exception:
                fan_speed_str = "N/A (Error)"

            # --- Print Dashboard ---
            clear_screen()
            print("--- System Thermal Monitor ---")
            print(f"GPU: {gpu_name.decode('utf-8')}")
            print("\n" + "="*30)
            print("         === CPU ===")
            print(f"Load:     {cpu_load:.1f}%")
            print(f"Temp:     {cpu_temp}")
            
            print("\n" + "="*30)
            print("         === GPU ===")
            print(f"Temp:     {gpu_temp}°C")
            print(f"Load:     {gpu_util}%")
            print(f"Fan Speed:{fan_speed_str}")
            print(f"VRAM:     {mem_used} / {mem_total} MB")
            print("="*30)

            # --- Check for Overheating ---
            if gpu_temp > CRITICAL_GPU_TEMP:
                print("\n" + "!"*30)
                print(f"  CRITICAL GPU TEMPERATURE: {gpu_temp}°C")
                print("  CONSIDER STOPPING YOUR TASK!")
                print("!"*30)
            
            time.sleep(2) # Refresh every 2 seconds

    except pynvml.NVMLError as e:
        print(f"Failed to initialize NVIDIA monitor: {e}")
        print("Make sure NVIDIA drivers are installed and you're not in WSL1.")
    except KeyboardInterrupt:
        print("\nStopping monitor...")
    finally:
        try:
            pynvml.nvmlShutdown()
            print("--- NVIDIA Monitoring Shutdown ---")
        except:
            pass # In case init failed

if __name__ == "__main__":
    # This call is needed for psutil.cpu_percent() to work correctly
    psutil.cpu_percent(interval=None) 
    time.sleep(0.1)
    main()