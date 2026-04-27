#!/usr/bin/env python
"""
Tag images with scene content categories using BLIP VQA.

For each image the script asks "Is it <description>?" for a set of predefined
content categories and saves yes/no answers to a JSON file.

Since all rendering styles of the same scene have the same content, you only
need to run this once per scene (e.g. on the 'original' style folder).
"""

import json
import argparse
import torch
from pathlib import Path
from PIL import Image
from tqdm.auto import tqdm
from transformers import BlipProcessor, BlipForQuestionAnswering


SCENARIO_PROMPTS = {
    'People': 'some people in a casual setting',
    'Portrait': "close-up photo of a person's face",
    'Landscape': 'natural scenery: mountains, fields, water, desert, canyon',
    'Buildings': 'exterior view of buildings, architectural structures',
    'Interior': 'indoor room, interior items',
    'Cloudy outdoor': 'overcast outdoor scene with diffuse lighting and soft shadows',
    'Sunny outdoor': 'bright outdoor scene with harsh shadows and high contrast',
    'Sunrise sunset': 'sky with vibrant colors near the horizon during dawn, dusk',
    'Flowers': 'close-up of blooming flowers or floral arrangements',
    'Animals': 'photo of an animal: pet, mammal, bird, fish, insect',
    'Food': 'appetizing close-up of prepared meal',
    'Night': 'low-light scene taken after dark with artificial lighting',
}

FLOWERS_ALIASES = {'bouquet', 'decoration', 'decorations', 'flower', 'flower vase', 'flowers'}


def tag_image(image_path: Path, processor, model, device: str,
              prompts: dict = SCENARIO_PROMPTS) -> dict:
    image = Image.open(image_path).convert('RGB')
    image_inputs = processor(images=[image], return_tensors='pt').to(device, torch.float16)

    questions = [f'Is it {desc}?' for desc in prompts.values()]
    text_inputs = processor(
        text=questions, padding=True, truncation=True,
        return_tensors='pt', max_length=32,
    ).to(device)

    inputs = {
        **image_inputs,
        **text_inputs,
        'pixel_values': image_inputs.pixel_values.repeat(len(questions), 1, 1, 1),
    }

    with torch.inference_mode():
        outputs = model.generate(**inputs)

    results = {}
    for i, category in enumerate(prompts):
        answer = processor.decode(outputs[i], skip_special_tokens=True)
        results[category] = answer
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images_dir', type=Path, required=True,
                        help='Directory containing scene images (one per scene)')
    parser.add_argument('--output', type=Path, required=True,
                        help='Output JSON file path')
    parser.add_argument('--device', type=str,
                        default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--ext', type=str, default='.jpeg')
    args = parser.parse_args()

    processor = BlipProcessor.from_pretrained('Salesforce/blip-vqa-base')
    model = BlipForQuestionAnswering.from_pretrained(
        'Salesforce/blip-vqa-base', torch_dtype=torch.float16,
    ).to(args.device).eval()

    images = sorted(args.images_dir.glob(f'*{args.ext}'))
    if not images:
        images = sorted(args.images_dir.glob(f'*{args.ext.upper()}'))

    results = {}
    for img_path in tqdm(images, desc='Tagging'):
        tags = tag_image(img_path, processor, model, args.device)
        # Normalise flower aliases → 'yes'
        if tags.get('Flowers') in FLOWERS_ALIASES:
            tags['Flowers'] = 'yes'
        results[img_path.name] = tags

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Tagged {len(results)} images → {args.output}')
