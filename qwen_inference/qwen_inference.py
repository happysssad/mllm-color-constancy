from PIL import Image
import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from typing import List, Union, Optional
import re
import random


class Qwen3VLBenchmarkInference:
    """
    Qwen3-VL inference adapted for benchmark tasks:
    - 1 context image (the question/scenario)
    - Up to 9 answer variant images (options to choose from)
    """
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-8B-Instruct",
        torch_dtype: torch.dtype = torch.bfloat16,
        device_map: str = "auto",
        use_flash_attn: bool = False
    ):
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
            attn_implementation="flash_attention_2" if use_flash_attn else "eager",
        )
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model.eval()
    
    def _load_image(self, image: Union[str, Image.Image]) -> Image.Image:
        """Load image from path or return PIL Image."""
        if isinstance(image, str):
            return Image.open(image).convert("RGB")
        return image.convert("RGB") if image.mode != "RGB" else image
    
    
    def infer_benchmark(
        self,
        context_image: Union[str, Image.Image],
        choice_images: List[Union[str, Image.Image]],
        question_text: str = "Which image best matches the context?",
        footer_text: str = "",
        choice_labels: Optional[List[str]] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.6,
        top_p: float = 0.9,
        return_raw: bool = False
    ) -> Union[str, dict]:
        """
        Run inference on benchmark format: 1 context + N choices (up to 9).
        
        Args:
            context_image: The main context/question image
            choice_images: List of answer variant images (1-9 images)
            question_text: The question to ask about the choices
            choice_labels: Custom labels for choices (default: A, B, C...)
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (lower for multiple choice)
            return_raw: Return full response dict or just answer
            prompt_template: Custom prompt template (overrides default)
        
        Returns:
            Generated text or dict with answer and metadata
        """
        if len(choice_images) > 9:
            raise ValueError("Maximum 9 choice images supported")
        if len(choice_images) == 0:
            raise ValueError("At least one choice image required")
        
        # Load all images
        context_img = self._load_image(context_image)
        choice_imgs = [self._load_image(img) for img in choice_images]
        
        # Build choice labels
        if choice_labels is None:
            choice_labels = [chr(65 + i) for i in range(len(choice_imgs))]
        
        original_indices = list(range(len(choice_imgs)))
        random.shuffle(original_indices)
        shuffled_imgs = [choice_imgs[i] for i in original_indices]

        content = []

        # Add the question
        content.append({
            "type": "text",
            "text": f"\n{question_text}\nReference:\n"
        })
        content.append({"type": "image", "image": context_img})

        content.append({
            "type": "text", 
            "text": "\nTest images:\n"
        })

        # Add each choice image with its label
        for choice_img, label in zip(shuffled_imgs, choice_labels):
            content.append({
                "type": "text",
                "text": f"Option {label}: "
            })
            content.append({
                "type": "image",
                "image": choice_img
            })
            content.append({
                "type": "text",
                "text": "\n"
            })
        
        final_instruction = f"\n{footer_text}\nAnswer:" if footer_text else "\nAnswer:"
        content.append({
            "type": "text",
            "text": final_instruction
        })

        messages = [{"role": "user", "content": content}]
        
        # Prepare inputs
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.model.device)
        
        # Generate
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
            )
        
        # Decode
        generated_ids_trimmed = [
            out_ids[len(in_ids):] 
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        raw_output = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]
        
        # Extract answer letter
        predicted_label = self._extract_answer(raw_output, choice_labels)
        
        if return_raw:
            return {
                "raw_output": raw_output,
                "predicted_label": predicted_label,
                "question": question_text,
                "num_choices": len(choice_imgs),
                "choice_labels": choice_labels,
                "shuffled_indices": original_indices 
            }
        
        return raw_output
    
    def _extract_answer(self, text: str, valid_labels: List[str]) -> Optional[str]:
        """Extract the answer label from generated text."""
        # Look for patterns like "A", "B", "Option A", "Answer: B", etc.
        text_upper = text.upper()
        
        patterns_end = [
            rf'CORRECT OPTION LETTER IS[:\s]+(?:\*\*|")?({ "|".join(valid_labels) })(?:\*\*|")?',
            rf'CORRECT OPTION(?: IS)?[:\s]+(?:\*\*|")?({ "|".join(valid_labels) })(?:\*\*|")?',
            rf'ANSWER(?: IS)?[:\s]+(?:\*\*|")?({ "|".join(valid_labels) })(?:\*\*|")?',
            rf'THEREFORE,?\s+(?:THE CORRECT OPTION IS|THE ANSWER IS)?\s*(?:\*\*|")?({ "|".join(valid_labels) })(?:\*\*|")?',
            rf'\s+IS\s+\*\*({ "|".join(valid_labels) })\*\*',
            rf'OPTION\s+({ "|".join(valid_labels) })\s+IS CORRECT',
        ]
        
        for pattern in patterns_end:
            matches = re.findall(pattern, text_upper)
            if matches:
                return matches[-1]
        
        stripped_text = text.strip().upper()
        cleaned_start = re.sub(r'[\*\"\']', '', stripped_text)
        for label in valid_labels:
            if cleaned_start == label or cleaned_start.startswith(f"{label}."):
                return label
            if cleaned_start.startswith(f"OPTION {label}"):
                return label
            if cleaned_start.startswith(f"ANSWER: {label}"):
                return label

        return None
    
    def batch_infer(
        self,
        benchmark_items: List[dict],
        **kwargs
    ) -> List[Union[str, dict]]:
        """
        Process multiple benchmark items.
        
        Each item dict should have:
        - context_image: path or PIL Image
        - choice_images: list of paths or PIL Images
        - question: (optional) question text
        """
        results = []
        for item in benchmark_items:
            result = self.infer_benchmark(
                context_image=item["context_image"],
                choice_images=item["choice_images"],
                question_text=item.get("question", "Which image best matches the context?"),
                **kwargs
            )
            results.append(result)
        return results


# ==================== USAGE EXAMPLES ====================

def example_single_inference():
    """Example: Single benchmark item inference."""
    
    inferencer = Qwen3VLBenchmarkInference(device_map="cuda:0")
    
    # Your benchmark structure
    context_img = "/alpha/lobarev_e/SimpleCube++/auxiliary/JPG/test_00_0046.jpg"  # The question/scene
    choice_imgs = [
        "/alpha/lobarev_e/SimpleCube++/auxiliary/JPG/test_00_0126.jpg", 
        "/alpha/lobarev_e/SimpleCube++/auxiliary/JPG/test_00_0057.jpg",
        "/alpha/lobarev_e/SimpleCube++/auxiliary/JPG/test_00_0125.jpg",
        # ... up to 9 images
    ]
    
    result = inferencer.infer_benchmark(
        context_image=context_img,
        choice_images=choice_imgs,
        question_text="Which image have warmer illumination?",
        return_raw=True,
        temperature=0.8,
        max_new_tokens=500
    )
    
    print(f"Predicted: {result['predicted_label']}")
    print(f"Full response: {result['raw_output']}")


def example_batch_inference():
    """Example: Batch processing benchmark dataset."""
    
    inferencer = Qwen3VLBenchmarkInference()
    
    # Simulate benchmark dataset
    benchmark_data = [
        {
            "context_image": "bench/ctx_001.jpg",
            "choice_images": [
                "bench/opt_001_a.jpg",
                "bench/opt_001_b.jpg",
                "bench/opt_001_c.jpg",
            ],
            "question": "Select the image with the same texture."
        },
        {
            "context_image": "bench/ctx_002.jpg",
            "choice_images": [
                "bench/opt_002_a.jpg",
                "bench/opt_002_b.jpg",
                "bench/opt_002_c.jpg",
                "bench/opt_002_d.jpg",
            ],
            "question": "Which object is most similar in function?"
        },
        # ... more items
    ]
    
    results = inferencer.batch_infer(benchmark_data, return_raw=True)
    
    # Calculate accuracy if you have ground truth
    correct = 0
    for item, result in zip(benchmark_data, results):
        predicted = result['predicted_label']
        # ground_truth = item.get('answer')  # Your ground truth
        # if predicted == ground_truth:
        #     correct += 1
        print(f"Item: {item['context_image']} -> Predicted: {predicted}")


def example_custom_prompt():
    """Example with custom prompt template for specific benchmark."""
    
    inferencer = Qwen3VLBenchmarkInference()
    
    # Custom template for specific benchmark style
    custom_template = """You are given a reference image and several candidate images.
Reference:
<image>

Candidates:
{choices}

Task: {question}
Select the best candidate by responding with only the letter."""
    
    result = inferencer.infer_benchmark(
        context_image="ref.jpg",
        choice_images=["c1.jpg", "c2.jpg", "c3.jpg"],
        question_text="Find the image depicting the identical instance.",
        prompt_template=custom_template,
        max_new_tokens=128
    )
    
    print(result)
    
if __name__ == "__main__":
    example_single_inference()