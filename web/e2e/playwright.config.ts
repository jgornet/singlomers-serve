import { defineConfig } from '@playwright/test'

const port = process.env.E2E_PORT ?? '18089'
const externalUrl = process.env.E2E_BASE_URL

export default defineConfig({
  testDir: './tests',
  timeout: 120_000,
  expect: { timeout: 60_000 },
  use: {
    baseURL: externalUrl ?? `http://127.0.0.1:${port}`,
    viewport: { width: 1280, height: 800 },
    headless: true,
  },
  ...(externalUrl
    ? {}
    : {
        webServer: {
          command: `E2E_PORT=${port} E2E_FIXTURE=/tmp/singlomers-e2e-sample.h5ad uv run --project .. python serve.py`,
          url: `http://127.0.0.1:${port}/live`,
          reuseExistingServer: false,
          timeout: 180_000, // serve.py builds the server
        },
      }),
})
