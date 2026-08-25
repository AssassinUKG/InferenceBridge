# IB Image/Chat Swap Certification — 23 July 2026

## Host and runtime

- Chat model: `Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-Q4_K_M.gguf`
- Chat context: 32,768 tokens
- Image engine: Qwen-Image-2512 Q6 through the pinned stable-diffusion.cpp runner
- Certification result: **PASS**
- Total suite time: 252.19 seconds
- Production gate after suite: `automatic_model_swap_enabled = true`

Every scenario performed the real managed chat unload and exact chat restore. The
failure simulator replaced only the expensive image renderer so cancellation,
timeout, crash, OOM, invalid-output, and repeated lifecycle tests could be
reproduced deterministically.

## Recovery matrix

| Scenario | Result | Duration |
| --- | --- | ---: |
| Cancellation recovery | Passed; cancelled as expected; chat restored | 15.15 s |
| Timeout recovery | Passed; timed out safely; chat restored | 44.20 s |
| Native crash recovery | Passed; native failure captured; chat restored | 14.47 s |
| OOM recovery | Passed; OOM failure captured; chat restored | 14.25 s |
| Invalid PNG recovery | Passed; corrupt output rejected; chat restored | 14.15 s |
| Repeated swap cycle 1 | Passed; output completed; chat restored | 16.30 s |
| Repeated swap cycle 2 | Passed; output completed; chat restored | 14.53 s |
| Repeated swap cycle 3 | Passed; output completed; chat restored | 14.03 s |
| Repeated swap cycle 4 | Passed; output completed; chat restored | 14.13 s |
| Repeated swap cycle 5 | Passed; output completed; chat restored | 17.21 s |
| Repeated swap cycle 6 | Passed; output completed; chat restored | 14.13 s |
| Repeated swap cycle 7 | Passed; output completed; chat restored | 14.13 s |
| Repeated swap cycle 8 | Passed; output completed; chat restored | 17.17 s |
| Repeated swap cycle 9 | Passed; output completed; chat restored | 14.17 s |
| Repeated swap cycle 10 | Passed; output completed; chat restored | 14.17 s |

The suite checked after every case that:

- the same chat model was loaded;
- the exact restore snapshot was unchanged;
- the restored llama-server child was healthy;
- no chat generation was left active;
- the image GPU reservation was released.

After the suite exited, neither the image runner nor a ghost llama-server
process remained.

## Real chat-to-image-to-chat test

A fresh desktop chat received this ordinary user request:

> Create a high-quality cinematic image of a red lighthouse on a rugged sea
> cliff at blue hour, with waves below and warm light glowing from the lantern.
> Use IB's best quality default settings.

The loaded Qwen chat model selected IB's code-owned `generate_image` tool and
refined the rendering prompt. IB then:

1. unloaded the chat runtime;
2. rendered with Qwen-Image-2512 Q6 at 1024×1024, 50 steps, CFG 2.5, and Euler;
3. validated the complete PNG and its dimensions;
4. persisted the image and structured tool result in the chat session;
5. restored the same Qwen model at 32,768 context.

Result:

- status: completed;
- render time: 216.57 seconds;
- file size: 2,140,269 bytes;
- seed: `2052725948`;
- output: `e0920dd0-3a7c-44d1-bf49-b3b367aac45b.png`;
- restored API health: `ok`;
- image runner processes after completion: 0;
- llama-server processes after completion: 1.

Visual inspection found a coherent, high-quality square composition with a red
lighthouse, warm illuminated lantern, blue-hour sky, rugged cliff, and crashing
waves matching the request.
