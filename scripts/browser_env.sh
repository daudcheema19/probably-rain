# source scripts/browser_env.sh before the browser tests, if Playwright's own browser or its libraries are missing
export CHROMIUM=$(find ~/.cache/ms-playwright/chromium_headless_shell-* -type f -name 'chrome-headless-shell' | tail -1)
export LD_LIBRARY_PATH=$(ls -d ~/portfolio/*/data/browser-libs/usr/lib/x86_64-linux-gnu | head -1)
