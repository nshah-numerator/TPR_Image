```mermaid
flowchart TD
    A[Start: match_and_advise()] --> B{Image URL accessible?}
    B -- No --> C[Title fallback via _title_fallback_with_ai()]
    B -- Yes --> D[get_brand_from_image(image_url)]
    D --> E{Extraction error / no brand / unreadable?}
    E -- Yes --> C
    E -- No --> F[Anchor filtering on extracted brand]
    F --> G{Filtered choices found?}
    G -- No --> H[No image candidate; title fallback via match_from_title()]
    G -- Yes --> I[_find_exact_match()]
    I -- Exact match --> J[Return exact image-based brand (100%)]
    I -- No --> K[_select_best_filtered_match()]
    K --> L{Score >= MATCH_THRESHOLD?}
    L -- Yes --> M[Return image-based match]
    L -- No --> N[_select_hybrid_title_candidate()]
    N --> O{Hybrid title candidate acceptable?}
    O -- Yes --> P[Return hybrid title+image match]
    O -- No --> H

    C --> Q[_title_fallback_with_ai() steps: AI title extract -> exact -> title candidates -> fuzzy fallback]
    Q --> R[Return title-based match or None]

    H --> R
```