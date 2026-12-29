"""Server configuration, and the client used to download models from Hugging Face"""
import huggingface_hub as hf

# Server configuration
class SegmentServerConfig:
    hf_models_path: str = None
    device: str = None
    n_cpu_threads = 2
    https_verify = True
    https_enabled = True
    mock_models = False
    # The nnInteractive weights to use: a folder of MIC-DKFZ/nnInteractive on
    # Hugging Face (e.g., "nnInteractive_v1.0"), None for the default
    nninteractive_model: str = None

# Global config
global_config = SegmentServerConfig()

# Configure the HTTP backend to use requests with custom settings
def config_hf_backend():
    import urllib3
    print(f'Configuring Huggingface HTTP backend, verify={global_config.https_verify}')
    if hasattr(hf, 'configure_http_backend'):
        import requests
        def backend_factory_requests() -> requests.Session:
            session = requests.Session()
            session.verify = global_config.https_verify
            return session
        hf.configure_http_backend(backend_factory=backend_factory_requests)
    elif hasattr(hf, 'set_client_factory') and not global_config.https_verify:
        # Newer huggingface_hub uses httpx (1.x) or httpx2 (2.x), and its default client
        # is fine unless HTTPS verification is disabled. A replacement client must be built
        # like the default one: Huggingface answers downloads with redirects, so without
        # follow_redirects=True every download fails with '307 Temporary Redirect'
        # These are huggingface_hub internals, which may change in a future
        # version: then we can't turn off verification, but we don't stop
        from huggingface_hub.utils import _http
        httpx_module = getattr(_http, 'httpx2', None) or getattr(_http, 'httpx', None)
        request_hook = getattr(_http, 'hf_request_event_hook', None)
        if httpx_module is None or request_hook is None:
            print(f'*** Warning: HTTPS verification can\'t be turned off for model downloads with '
                  f'huggingface_hub {hf.__version__}, so it stays on ***')
        else:
            hf.set_client_factory(lambda : httpx_module.Client(
                event_hooks={"request": [request_hook]},
                follow_redirects=True,
                timeout=None,
                verify=global_config.https_verify))
    if not global_config.https_verify:
        urllib3.disable_warnings()
        print('*** Warning: HTTPS verification is disabled! ***')
