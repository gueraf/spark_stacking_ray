#!/usr/bin/env python3
import sys
import subprocess
import getpass
import threading
import argparse

# Reusing helper functions from start_kubeflow.py

def run_ssh_cmd(ip, cmd, check=True, stream_output=False, env=None):
    ssh_cmd = ["ssh", "-T", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", ip, cmd]
    if stream_output:
        return subprocess.run(ssh_cmd, check=check, env=env)
    else:
        return subprocess.run(ssh_cmd, check=check, capture_output=True, text=True, env=env)

def discover_nodes(auto_confirm=False):
    print("Discovering nodes (using Avahi)...")
    preferred_iface = None
    try:
        out = subprocess.check_output("ibdev2netdev | grep 'Up' | grep -v 'p2p'", shell=True).decode()
        for line in out.splitlines():
            if "==>" in line:
                preferred_iface = line.split("==>")[1].strip().split()[0]
                break
    except:
        pass

    try:
         out = subprocess.check_output("avahi-browse -p -r -f -t _ssh._tcp", shell=True).decode()
         ips = set()
         for line in out.splitlines():
             if not line.startswith("="): continue
             parts = line.split(";")
             if len(parts) > 7:
                 iface = parts[1]
                 ip = parts[7]
                 if ":" in ip: continue
                 if preferred_iface and iface != preferred_iface:
                     continue
                 ips.add(ip)
         nodes = sorted(list(ips))
    except Exception as e:
        print(f"Discovery failed: {e}")
        nodes = ["127.0.0.1"]

    print(f"Found nodes: {nodes}")
    if auto_confirm:
        print("Auto-confirming node list.")
        return nodes
    
    while True:
        c = input("Confirm node list (Y/n/manual): ").strip().lower()
        if c == '' or c == 'y': return nodes
        if c == 'n': sys.exit(0)
        if c == 'manual':
             m = []
             print("Enter IPs (Empty to finish):")
             while True:
                 x = input("> ").strip()
                 if not x: break
                 m.append(x)
             return m

def delete_ray_docker_containers(ip):
    print(f"[{ip}] Deleting 'ray_cluster_node' Docker container...")
    cmd = "docker rm -f ray_cluster_node || true" # '|| true' to prevent error if container not found
    try:
        run_ssh_cmd(ip, cmd, stream_output=True)
        print(f"[{ip}] 'ray_cluster_node' container deleted.")
    except Exception as e:
        print(f"[{ip}] Error deleting container: {e}")

def stop_kubeflow_training_operator(head_ip, sudo_pass):
    print(f"\n>>> Deleting Kubeflow Training Operator on {head_ip}...")
    manifest_target = "github.com/kubeflow/training-operator/manifests/overlays/standalone?ref=v1.9.0"
    
    # Use kubectl delete -k with --server-side to match the apply command
    cmd = f"echo '{sudo_pass}' | sudo -S kubectl delete --server-side -k \"{manifest_target}\""
    
    try:
        run_ssh_cmd(head_ip, cmd, stream_output=True)
        print("Kubeflow Training Operator deleted successfully.")
    except subprocess.CalledProcessError as e:
        print(f"Error deleting Kubeflow Training Operator: {e}")
        print("This might happen if it was not installed or already deleted.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

def main():
    parser = argparse.ArgumentParser(description="Stop Kubeflow Training Operator and Ray containers")
    parser.add_argument("-y", "--yes", action="store_true", help="Auto-confirm node list")
    args = parser.parse_args()

    nodes = discover_nodes(auto_confirm=args.yes)
    if not nodes:
        print("No nodes found.")
        sys.exit(1)

    head_ip = nodes[0]

    # Prompt for sudo password once
    print("\nNOTE: Kubectl commands may require sudo privileges on the remote head node.")
    sudo_pass = getpass.getpass("Enter remote sudo password for user 'fabian': ")

    stop_kubeflow_training_operator(head_ip, sudo_pass)
    
    print("\n>>> Deleting Ray Docker containers on all nodes (Parallel)...")
    ray_delete_threads = []
    for ip in nodes:
        t = threading.Thread(target=delete_ray_docker_containers, args=(ip,))
        t.start()
        ray_delete_threads.append(t)
    for t in ray_delete_threads:
        t.join()
    
    print("\nKubeflow stop script finished. You may need to manually delete specific jobs if they are still running.")

if __name__ == "__main__":
    main()
