import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './browser-tests',
  fullyParallel: false,
  workers: 1,
  // Button colours fade for 150 ms; reduced motion keeps contrast checks from measuring mid-fade.
  use: { baseURL: 'http://127.0.0.1:5173', browserName: 'chromium', channel: process.env.PW_CHANNEL || 'chrome', headless: true, contextOptions: { reducedMotion: 'reduce' }, trace: 'retain-on-failure', screenshot: 'only-on-failure' },
  webServer: { command: 'npm run dev', url: 'http://127.0.0.1:5173', reuseExistingServer: !process.env.CI, timeout: 30000 },
});
