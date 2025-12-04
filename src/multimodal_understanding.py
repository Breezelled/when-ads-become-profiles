import os
import io
import json
import concurrent.futures
from google import genai
from google.genai import types
import PIL.Image
import concurrent.futures
import threading
from tqdm import tqdm

PROJECT_ID = "your-project-id"
LOCATION = "your-location"
MODEL_NAME = "gemini-2.0-flash"
DOWNLOAD_DIR = "your-download-directory"

def generate(client, model, image_filenames, title, upper_texts):
    parts = []

    for image_filename in image_filenames:
        full_path = os.path.join(DOWNLOAD_DIR, image_filename)
        with PIL.Image.open(full_path) as img:
            mime_type = PIL.Image.MIME.get(img.format)
            img_byte_arr = io.BytesIO()
            img.save(img_byte_arr, format=img.format)
            image_bytes = img_byte_arr.getvalue()
            image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
            parts.append(image_part)

    upper_texts_str = ", ".join(f"'{text}'" for text in upper_texts)

    text_prompt = f"""Analyze the given advertisement image and extract key elements that define the ad’s message.

- Identify the **main product or service** being advertised.
- Recognize and describe **any visible brand names, logos, slogans, and textual content** in the image.
- Highlight the **visual composition** of the ad, including colors, artistic style, and notable imagery.
- Use the provided **marketing slogan as an additional reference** to align the advertisement description with its intended message.
  - Extract **only concrete entities** (e.g., product name, brand name, key features) from the slogan if they are relevant to the image.
  - If the slogan contains **specific product details or unique identifiers** (such as a brand name or material type), ensure they are naturally incorporated into the description.
  - Do **not ignore** key entities from the slogan if they provide relevant information, but also do not directly quote the slogan.
- **DO NOT return an empty caption and empty key_entities_in_images_and_slogan. Always generate a description based on the best available information.**

The title of the advertisment(s) is: **{title}**.
The provided marketing slogan for the advertisement(s) is: **{upper_texts_str}**.
Ensure that key entities from the title and slogan(s) are considered when describing the advertisement,  but do not forcefully include the title and slogan(s) if it is not relevant.

Then, based on the image and textual content (including the title and slogan(s)), select one or more categories from the provided IAB Tier 1 list to fill the `iab_category_tier_1` field.

Additionally, generate a set of **free-form descriptive labels** for the `descriptive_category` field.  These should reflect the advertisement’s overall **style, tone, or communication strategy**, such as how it visually presents itself, the emotional or rhetorical tone it uses, or the intent behind its messaging.  These labels are **not tied to product or industry categories**, and should be inferred freely based on the ad’s content, presentation, and message. Avoid using predefined taxonomies; instead, describe what kind of ad this feels like from a communication or stylistic point of view."""
    
    text_part = types.Part.from_text(text=text_prompt)
    parts.append(text_part)

    contents = [
        types.Content(
            role="user",
            parts=parts,
        ),
    ]

    generate_content_config = types.GenerateContentConfig(
        temperature=0.3,
        response_mime_type="application/json",
        response_schema=genai.types.Schema(
            type = genai.types.Type.OBJECT,
            required = ["key_entities_in_images_and_slogan", "caption", "iab_category_tier_1", "descriptive_category"],
            properties = {
                "key_entities_in_images_and_slogan": genai.types.Schema(
                    type = genai.types.Type.ARRAY,
                    items = genai.types.Schema(
                        type = genai.types.Type.STRING,
                    ),
                ),
                "caption": genai.types.Schema(
                    type = genai.types.Type.STRING,
                ),
                "iab_category_tier_1": genai.types.Schema(
                    type = genai.types.Type.ARRAY,
                    items = genai.types.Schema(
                        type = genai.types.Type.STRING,
                        enum = [
          "Ad Safety Risk",
          "Adult Products and Services",
          "Alcohol",
          "Business and Industrial",
          "Cannabis",
          "Clothing and Accessories",
          "Collectables and Antiques",
          "Computer Software",
          "Consumer Electronics",
          "Consumer Packaged Goods",
          "Cosmetic Services",
          "Culture and Fine Arts",
          "Dating",
          "Debated Sensitive Social Issue",
          "Dieting and Weightloss",
          "Durable Goods",
          "Education and Careers",
          "Events and Performances",
          "Family and Parenting",
          "Finance and Insurance",
          "Fitness Activities",
          "Food and Beverage Services",
          "Gambling",
          "Gifts and Holiday Items",
          "Green/Eco",
          "Health and Medical Services",
          "Home and Garden Services",
          "Legal Services",
          "Media",
          "Metals",
          "Non-Fiat Currency",
          "Non-Profits",
          "Personal/Consumer Telecom",
          "Pet Ownership",
          "Pharmaceuticals",
          "Politics",
          "Real Estate",
          "Religion and Spirituality",
          "Retail",
          "Sexual Health",
          "Sporting Goods",
          "Tobacco",
          "Travel and Tourism",
          "Vehicles",
          "Weapons and Ammunition"
        ],
                    ),
                ),
                "descriptive_category": genai.types.Schema(
                    type = genai.types.Type.ARRAY,
                    items = genai.types.Schema(
                        type = genai.types.Type.STRING,
                    ),
                ),
            },
        ),
    )

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=generate_content_config,
    )

    prompt_tokens = 0
    candidates_tokens = 0
    total_tokens = 0
    
    if hasattr(response, 'usage_metadata') and response.usage_metadata:
        prompt_tokens = getattr(response.usage_metadata, 'prompt_token_count', 0)
        candidates_tokens = getattr(response.usage_metadata, 'candidates_token_count', 0)
        total_tokens = getattr(response.usage_metadata, 'total_token_count', 0)

    result_dict = json.loads(response.text)

    return result_dict, prompt_tokens, candidates_tokens, total_tokens

def process_item(item, client):
    title = item.get("title", "")
    upper_texts = item.get("upper_texts", [])
    image_filenames = item.get("extracted_image_urls", [])
    
    valid_image_filenames = [fname for fname in image_filenames if os.path.exists(os.path.join(DOWNLOAD_DIR, fname))]
    
    p_tokens, c_tokens, t_tokens = 0, 0, 0
    result = {}

    try:
        result, p_tokens, c_tokens, t_tokens = generate(client, MODEL_NAME, valid_image_filenames, title, upper_texts)
    except Exception as e:
        id = item.get("media_id")
        print(f"process '{id}': {e}")
        with open("error_to_retry.log", "a", encoding="utf-8") as log_file:
            log_file.write(f"process '{id}': {e}\n")
        result = {}
    
    for key in ["extracted_image_urls", "upper_texts", "title", "image_urls"]:
        item.pop(key, None)
    item.update(result)

    return item, p_tokens, c_tokens, t_tokens

def main():
    data = []
    with open("media_to_retry.json", "r", encoding="utf-8") as f:
        for line in f:
            try:
                data.append(json.loads(line))
            except Exception as e:
                print(f"skip: {e}")
        print(f"Loaded {len(data)} items.")

    client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)

    total_prompt_tokens = 0
    total_candidates_tokens = 0
    grand_total_tokens = 0
    processed_count = 0

    file_lock = threading.Lock()

    print(f"Starting processing for {len(data)} items...")

    try:
        with open("media_generated.json", "w", encoding="utf-8") as outfile, \
             concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:

            futures = [executor.submit(process_item, item, client) for item in data]

            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Processing Items"):
                try:
                    updated_item, p_tokens, c_tokens, t_tokens = future.result()

                    total_prompt_tokens += p_tokens
                    total_candidates_tokens += c_tokens
                    grand_total_tokens += t_tokens

                    if any(k in ["key_entities_in_images_and_slogan", "caption", "iab_category_tier_1", "descriptive_category"] for k in updated_item):
                        with file_lock:
                            outfile.write(json.dumps(updated_item, ensure_ascii=False) + "\n")

                    processed_count += 1
                    if processed_count % 100 == 0:
                        print(f"\n--- Progress ({processed_count}/{len(futures)}) ---")
                        print(f"  Cumulative Prompt Tokens: {total_prompt_tokens}")
                        print(f"  Cumulative Candidates Tokens: {total_candidates_tokens}")
                        print(f"  Cumulative Total Tokens: {grand_total_tokens}")
                        print("-" * 25)

                except Exception as e:
                     print(f"\nError processing future or writing result: {e}")

    except IOError as e:
        print(f"Error opening or writing to media_generated.json: {e}")
    except Exception as e:
        print(f"An unexpected error occurred during processing: {e}")

    print("\nProcessing finished.")
    print("-" * 30)
    print(f"Items processed: {processed_count}")
    print("-" * 30)
    print(f"Final Cumulative Prompt Tokens: {total_prompt_tokens}")
    print(f"Final Cumulative Candidates Tokens: {total_candidates_tokens}")
    print(f"Final Grand Total Tokens: {grand_total_tokens}")
    print("-" * 30)
    print("Output written to media_generated.json")

if __name__ == "__main__":
    main()