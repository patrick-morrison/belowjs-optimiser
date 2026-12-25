import { encodeBelowKtx, releaseBelowKtxResources } from "./belowktx-encoder.js?v=belowktx-20261225";

self.onmessage = async (event) => {
    const { id, action, imageBuffer, options } = event.data || {};
    if (action === 'release') {
        try {
            await releaseBelowKtxResources();
            self.postMessage({ id, ok: true, released: true });
        } catch (err) {
            self.postMessage({ id, ok: false, error: err instanceof Error ? err.message : String(err) });
        }
        return;
    }
    try {
        self.postMessage({ id, phase: 'initialized' });
        const { ktx2, diagnostics } = await encodeBelowKtx(imageBuffer, options);
        const output = ktx2.byteOffset === 0 && ktx2.byteLength === ktx2.buffer.byteLength
            ? ktx2.buffer
            : ktx2.slice().buffer;
        self.postMessage({ id, ok: true, ktx2Buffer: output, diagnostics }, [output]);
    } catch (err) {
        self.postMessage({
            id,
            ok: false,
            error: err instanceof Error ? err.message : String(err),
        });
    }
};
