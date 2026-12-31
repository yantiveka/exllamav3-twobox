# Архитектура Two-Box Split для ExLlamaV3 (2 ПК × 8× RTX 3060)

## 1. Распределение компонентов
* **Узел `front` (ПК 1, 8× GPU):** Tokenizer, API/Generator, Embedding, слои `[0, K)`, KV-кэш слоёв `[0, K)`.
* **Узел `back` (ПК 2, 8× GPU):** Слои `[K, N)`, KV-кэш слоёв `[K, N)`, RMSNorm, `lm_head`, Sampler.
* **Транспорт:** TCP (`TCP_NODELAY=1`), бинарный фрейминг `EXL3`, тензоры в `bfloat16`, HMAC-SHA256 при старте.

## 2. Sequence-диаграмма жизненного цикла запроса

```mermaid
sequenceDiagram
    autonumber
    participant Gen as Front: Generator
    participant M_F as Front: Model [0..K)
    participant Link as TCP Link (1 GbE)
    participant M_B as Back: Model [K..N) + Head

    Note over Gen,M_B: Инициализация нового диалога
    Gen->>Link: CMD_RESET (slot_id)
    Link->>M_B: Очистка KV-кэша для slot_id

    Note over Gen,M_B: Фаза 1: Prefill (чанки 1..M-1 без возврата логитов)
    loop Промежуточные чанки prefill (return_logits=False)
        Gen->>M_F: forward(chunk_ids, past_len)
        M_F->>Link: CMD_HOP (x: [bsz, chunk, dim], flags=0, past_len)
        Link->>M_B: recv_hop -> forward [K..N) (обновление KV-кэша)
    end

    Note over Gen,M_B: Фаза 2: Последний чанк prefill и шаги Decode (return_logits=True)
    loop Каждый шаг генерации токена
        Gen->>M_F: forward(token_ids, past_len)
        M_F->>Link: CMD_HOP (x: [bsz, seq, dim], flags=LAST_STEP, past_len, sample_cfg)
        Link->>M_B: recv_hop -> forward [K..N) -> lm_head
        alt Режим продакшена (быстрый, 4 байта)
            M_B->>M_B: Sampler (top-p / temp)
            M_B->>Link: CMD_TOKEN (next_token_id: int32 [bsz, 1])
        else Режим отладки / KL-теста
            M_B->>Link: CMD_LOGITS (logits: bf16 [bsz, 1, vocab])
        end
        Link->>Gen: next_token_id / logits
    end
```

## 3. Инварианты (строгие правила)
1. **Единый планировщик:** Только `front` управляет очередью запросов, `past_len` и остановкой по EOS. `back` работает строго как ведомый (stateless по отношению к тексту, stateful только по KV-кэшу).
2. **Устройство приёма:** На `back` приёмный тензор из сети всегда кладётся на `model.active_modules[0].device` (устройство слоя `K`), а не жёстко на `cuda:0`.
3. **Устойчивость к обрыву:** При потере связи `back` сбрасывает KV-кэш и возвращается в `accept()`, а `front` переподключается и перезапускает текущий запрос с `past_len = 0`.
