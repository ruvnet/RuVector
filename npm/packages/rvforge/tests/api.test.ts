import { ForgeApiClient } from '../src/api';

function recordingFetch() {
  const calls: Array<{ url: string; headers: Record<string, string> }> = [];
  const fetchImpl = (async (url: string, init: { headers: Record<string, string> }) => {
    calls.push({ url: String(url), headers: init.headers });
    return new Response(new Uint8Array([1, 2, 3]), { status: 200 });
  }) as unknown as typeof fetch;
  return { calls, fetchImpl };
}

describe('ForgeApiClient.fetchArtifact', () => {
  const baseUrl = 'https://forge.example.com/api';

  it('sends the bearer token to artifact URLs on the build service origin', async () => {
    const { calls, fetchImpl } = recordingFetch();
    const client = new ForgeApiClient({ baseUrl, token: 'secret-token', fetchImpl });
    await client.fetchArtifact('https://forge.example.com/artifacts/a.rvf');
    expect(calls[0].headers.authorization).toBe('Bearer secret-token');
  });

  it('resolves relative artifact URLs against the build service', async () => {
    const { calls, fetchImpl } = recordingFetch();
    const client = new ForgeApiClient({ baseUrl, token: 'secret-token', fetchImpl });
    await client.fetchArtifact('/artifacts/a.rvf');
    expect(calls[0].url).toBe('https://forge.example.com/artifacts/a.rvf');
    expect(calls[0].headers.authorization).toBe('Bearer secret-token');
  });

  it('does not send the bearer token to another origin', async () => {
    const { calls, fetchImpl } = recordingFetch();
    const client = new ForgeApiClient({ baseUrl, token: 'secret-token', fetchImpl });
    const body = await client.fetchArtifact('https://storage.other.example/bucket/a.rvf?sig=x');
    expect(body.byteLength).toBe(3);
    expect(calls[0].headers.authorization).toBeUndefined();
  });

  it('refuses non-http(s) artifact URLs', async () => {
    const { calls, fetchImpl } = recordingFetch();
    const client = new ForgeApiClient({ baseUrl, token: 'secret-token', fetchImpl });
    await expect(client.fetchArtifact('file:///etc/passwd')).rejects.toThrow(/http/i);
    expect(calls).toHaveLength(0);
  });
});
