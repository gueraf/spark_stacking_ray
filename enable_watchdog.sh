#!/bin/bash
# This script enables the hardware watchdog by modifying /etc/systemd/system.conf.
# It should be run with sudo.

CONF_FILE="/etc/systemd/system.conf"

echo "Configuring hardware watchdog in $CONF_FILE..."

# Function to update or add a setting
update_setting() {
    local key=$1
    local value=$2
    if grep -q "^#\?$key=" "$CONF_FILE"; then
        # Replace existing line (commented or not)
        sed -i "s|^#\?$key=.*|$key=$value|" "$CONF_FILE"
    else
        # Append to the end of the file if not found
        echo "$key=$value" >> "$CONF_FILE"
    fi
}

# Apply settings
update_setting "RuntimeWatchdogSec" "60s"
update_setting "RebootWatchdogSec" "10min"

echo "Watchdog settings updated:"
grep -E "RuntimeWatchdogSec|RebootWatchdogSec" "$CONF_FILE"

echo ""
echo "To apply changes without rebooting, run: sudo systemctl daemon-reexec"
sudo systemctl daemon-reexec
echo "Changes applied via daemon-reexec."
echo "Note: Hardware support for the watchdog is required for these settings to take effect."
