# Optional GPU worker for Constella Zero

The Mac can run the current trials. A second machine would help with parallel Stella encoding for larger training samples.

## Connect directly to Ubuntu in WSL 2

Use this route if the Windows host does not already run Tailscale. [Tailscale recommends running just one client](https://tailscale.com/docs/install/windows/wsl2) and normally puts it on Windows. This setup puts it inside Ubuntu so SSH lands directly in Linux. If Windows already runs Tailscale, keep it there and skip these instructions.

In Ubuntu, check the Linux username and GPU.

```bash
whoami
nvidia-smi
ps -p 1 -o comm=
```

If the last command shows systemd, continue. Otherwise, follow [Microsoft's instructions for enabling systemd](https://learn.microsoft.com/en-us/windows/wsl/systemd). Save open work before restarting WSL.

If the reset removed Tailscale, run the [official Linux installer](https://tailscale.com/docs/install/linux).

```bash
curl -fsSL https://tailscale.com/install.sh | sh
```

Enable the service and sign in to the same tailnet as the Mac.

```bash
sudo systemctl enable --now tailscaled
sudo tailscale up
sudo tailscale set --ssh
tailscale ip -4
```

Keep Ubuntu open. Share the Linux username and the printed Tailscale IP with me. Keep sign-in links, keys, and credentials private. I can verify the connection and GPU from the Mac.

[Tailscale SSH](https://tailscale.com/docs/features/tailscale-ssh) uses the tailnet's access rules. The policy must allow the Mac to reach the Linux machine on TCP port 22 and SSH as the selected user. No router port forwarding is needed.

## Overnight update

Dylan supplied a separate shared Mac Studio instead. The Studio ran two bounded CPU jobs together, then offline teacher probes. Use a private directory with local dependency caches and no changes to shared packages or services. Keep the laptop as the reference machine for exact quality and end-to-end retrieval timing.
