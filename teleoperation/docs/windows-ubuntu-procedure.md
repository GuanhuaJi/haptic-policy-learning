# Windows ↔ Ubuntu procedure

End-to-end startup flow that brings up the Windows haptic sender, the Ubuntu admittance controller, and verifies the RX/TX signal path between them.

> See also: [Robot control procedure](./robot-control-procedure.md) for the Simulink / RTOS side.

## 1. Setup

* **\[Win PC]** Clone the repository:

  ```powershell
  git clone https://github.com/RyogaYuzawa/Haptic-Robot-Learning
  ```

## 2. SSH to Ubuntu PC from Windows

Add the following entry to your `~/.ssh/config`:

```ssh-config
Host MSC-Fanuc-Ubuntu
    HostName 192.168.1.201
    User msc
    Port 22
    ForwardAgent no
    ServerAliveInterval 30
```

Then connect to the MSC Ubuntu PC:

```powershell
ssh MSC-Fanuc-Ubuntu
```

## 3. First-time setup only

* **\[Ubuntu PC]** Install HDAPI and the haptic devices following the instructions in `0-env/README.md`:

  ```bash
  cd ./Haptic-Robot-Learning/0-env
  ```

## 4. Run the Windows sender app

1. Connect the Ethernet cable and the haptic device via USB.
2. **\[Win PC PowerShell]** Ensure the USB-local IP is configured:

   ```powershell
   .\ensure-usb-local-ip.ps1
   ```

   Click **OK** when the PowerShell window prompts.
3. **\[Win PC PowerShell]** Launch the GUI app:

   ```powershell
   cd .\1-sender-app-haptic-dev\gui-app
   .\run-gui-app.ps1
   ```

   The GUI app starts.

## 5. Run the Ubuntu controller

On the MSC Ubuntu PC:

```bash
cd ./FANUC85_Control
source .venv/bin/activate
python 3-admittance_controller_consolidate.py
```

## 6. Verify the signal path

* Ensure the Windows app is active and **RX/TX** signals are flowing.

* Press the foot pedal and confirm the value is reflected correctly on the RTOS window.

## 7. Simulink machine

* Turn **Brake off**.

* Turn **Torque sensor on**.

* Turn **Hole**\~.
