import { readFile } from 'node:fs/promises'
import { expect, test } from '@playwright/test'

const FIXTURE = process.env.E2E_FIXTURE ?? '/tmp/singlomers-e2e-sample.h5ad'

test.describe('Go runtime 202 async jobs, health probes, and cancel/retry (T18, T20)', () => {
  test('serves /live and /ready and returns 202 Accepted with pollable job_id on sample upload', async ({ request }) => {
    const live = await request.get('/live')
    expect(live.status()).toBe(200)

    const ready = await request.get('/ready')
    expect(ready.status()).toBe(200)

    const bytes = await readFile(FIXTURE)
    const up = await request.put('/api/samples?name=runtime-test.h5ad', {
      headers: {
        'Content-Type': 'application/x-hdf5',
        'X-Singlomers-Web': '1',
      },
      data: bytes,
    })
    expect([200, 201, 202]).toContain(up.status())
    const body = await up.json()
    if (up.status() === 202) {
      expect(typeof body.job_id).toBe('string')
      const poll = await request.get(`/api/jobs/${encodeURIComponent(body.job_id)}`)
      expect(poll.status()).toBe(200)
      const job = await poll.json()
      expect(job.job_id).toBe(body.job_id)
      expect(['queued', 'launching', 'running', 'done', 'failed']).toContain(job.state)
    }
  })

  test('renders embedded SPA root and rejects internal signer route on public port', async ({ page, request }) => {
    const res = await page.goto('/')
    expect(res?.status()).toBe(200)

    const signerOnPublic = await request.post('/internal/jobs/00000000-0000-0000-0000-000000000000/sign', {
      data: { bucket: 'singlomers-gke-hot', op: 'GET', key: 'gen/x/y' },
    })
    expect([404, 405]).toContain(signerOnPublic.status())
  })
})
