from PIL import Image
import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from typing import List, Union, Optional
import re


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
    
    def _build_choice_prompt(self, num_choices: int, choice_labels: Optional[List[str]] = None) -> str:
        """Build the choice enumeration part of prompt."""
        if choice_labels is None:
            # Default: A, B, C, D, E, F, G, H, I
            choice_labels = [chr(65 + i) for i in range(num_choices)]
        
        choice_lines = []
        for i, label in enumerate(choice_labels[:num_choices]):
            choice_lines.append(f"Option {label}: <image>")
        
        return "\n".join(choice_lines)
    
    def infer_benchmark(
        self,
        context_image: Union[str, Image.Image],
        choice_images: List[Union[str, Image.Image]],
        question_text: str = "Which image best matches the context?",
        choice_labels: Optional[List[str]] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.6,
        top_p: float = 0.9,
        return_raw: bool = False,
        prompt_template: Optional[str] = None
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
        
        # Build message content
        content = []
        
        # Default template if not provided
        if prompt_template is None:
            prompt_template = """Context image:
<image>

{choices}

Question: {question}
Answer with the letter of the correct option (e.g., "A", "B", etc.) and briefly explain why."""
        
        # Build choices string
        choices_str = self._build_choice_prompt(len(choice_imgs), choice_labels)
        
        # Format final prompt
        final_prompt = prompt_template.format(
            choices=choices_str,
            question=question_text
        )
        
        # Build content sequence: context image first, then choice images in order
        # We need to split the prompt and insert images at <image> markers
        
        prompt_parts = final_prompt.split("<image>")
        content = []
        
        # Add context image at the very beginning (before first <image> if present)
        # Actually, let's be more explicit: context first, then choices
        
        # Reconstruct: Context image, then prompt with choice images inline
        content.append({"type": "image", "image": context_img})
        
        # Now add text up to first choice
        # Simple approach: explicit structure
        content.append({
            "type": "text", 
            "text": "Context image (above). Now examine the following options:\n\n"
        })
        
        # Add each choice image with its label
        for i, (choice_img, label) in enumerate(zip(choice_imgs, choice_labels)):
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
        
        # Add the question
        content.append({
            "type": "text",
            "text": f"\n{question_text}\nAnswer with the letter of the correct option."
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
                "choice_labels": choice_labels
            }
        
        return raw_output
    
    def _extract_answer(self, text: str, valid_labels: List[str]) -> Optional[str]:
        """Extract the answer label from generated text."""
        # Look for patterns like "A", "B", "Option A", "Answer: B", etc.
        text_upper = text.upper()
        
        # Priority: exact matches at start
        for label in valid_labels:
            # Check for "A", "B", etc. at very beginning
            if text.strip().upper().startswith(label):
                return label
        
        # Look for "OPTION X" or "ANSWER: X" patterns
        patterns = [
            rf'\bOPTION\s+({ "|".join(valid_labels) })\b',
            rf'\bANSWER[:\s]+({ "|".join(valid_labels) })\b',
            rf'\bCHOICE[:\s]+({ "|".join(valid_labels) })\b',
            rf'\bIS\s+({ "|".join(valid_labels) })\b',
            rf'\b({ "|".join(valid_labels) })\b',  # Last resort: any occurrence
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text_upper)
            if match:
                return match.group(1).upper()
        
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