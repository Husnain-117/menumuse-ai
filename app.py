from flask import Flask, render_template, request, jsonify, send_from_directory, send_file
from flask_socketio import SocketIO
import os
import json
import time
from io import BytesIO
from zipfile import ZipFile
from src.style_analyzer import StyleAnalyzer
from src.description_generator import DescriptionGenerator
from src.image_generator import ImageGenerator
from src.consistency_checker import ConsistencyChecker
from config import Config


app = Flask(__name__)
app.config.from_object(Config)
socketio = SocketIO(app, cors_allowed_origins="*")

# Initialize components
style_analyzer = StyleAnalyzer()
desc_generator = DescriptionGenerator()
image_generator = ImageGenerator()
consistency_checker = ConsistencyChecker()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/generate', methods=['POST'])
def generate():
    """Main endpoint for generating menu images"""
    try:
        # JSON mode: simple single-image generation for modern UI
        if request.is_json:
            data = request.get_json() or {}
            prompt = data.get('prompt', '').strip()

            if not prompt:
                return jsonify({'success': False, 'error': 'Missing prompt'}), 400

            # Direct SDXL call without style analysis; description == prompt
            timestamp = int(time.time())
            filename = f"single_{timestamp}.png"
            output_path = os.path.join(Config.GENERATED_IMAGES_PATH, filename)

            os.makedirs(Config.GENERATED_IMAGES_PATH, exist_ok=True)
            image_path = image_generator.generate_image(prompt, style_prompt="", output_path=output_path)

            if not image_path:
                return jsonify({'success': False, 'error': 'Image generation failed'}), 500

            image_url = f"/generated/{filename}"
            return jsonify({'success': True, 'image_url': image_url, 'prompt': prompt})

        # Get uploaded reference images
        reference_files = request.files.getlist('reference_images')
        logo_file = request.files.get('logo')
        dish_names = request.form.get('dishes').split('\n')
        dish_names = [d.strip() for d in dish_names if d.strip()]

        # Save reference images
        ref_paths = []
        for i, file in enumerate(reference_files):
            path = os.path.join(Config.REFERENCE_IMAGES_PATH, f"ref_{i}.jpg")
            file.save(path)
            ref_paths.append(path)

        # Save optional logo
        logo_path = None
        if logo_file:
            os.makedirs(Config.REFERENCE_IMAGES_PATH, exist_ok=True)
            logo_path = os.path.join(Config.REFERENCE_IMAGES_PATH, "logo.png")
            logo_file.save(logo_path)

        # Step 1: Analyze style
        print("\n=== STEP 1: Analyzing style ===")
        socketio.emit('progress', {'stage': 'style', 'status': 'start'})
        style_features = style_analyzer.extract_style_features(ref_paths)
        style_prompt = style_analyzer.build_style_prompt(style_features)
        print(f"Style prompt: {style_prompt}")
        socketio.emit('progress', {'stage': 'style', 'status': 'complete'})

        # Step 2: Generate descriptions
        print("\n=== STEP 2: Generating descriptions ===")
        socketio.emit('progress', {'stage': 'descriptions', 'status': 'start', 'total': len(dish_names)})
        descriptions = {}
        for dish_name in dish_names:
            desc = desc_generator.generate_description(dish_name, style_prompt)
            descriptions[dish_name] = desc
            socketio.emit('progress', {
                'stage': 'descriptions',
                'status': 'item_complete',
                'dish': dish_name,
                'completed': len(descriptions),
                'total': len(dish_names)
            })
        socketio.emit('progress', {'stage': 'descriptions', 'status': 'complete', 'total': len(dish_names)})

        # Step 3: Generate images
        print("\n=== STEP 3: Generating images ===")
        socketio.emit('progress', {'stage': 'images', 'status': 'start', 'total': len(dish_names)})
        generated_images = {}
        count = 0
        for dish_name, desc in descriptions.items():
            img_map = image_generator.generate_batch_images(
                {dish_name: desc},
                style_prompt,
                Config.GENERATED_IMAGES_PATH,
                logo_path=logo_path
            )
            generated_images.update(img_map)
            count += 1
            socketio.emit('progress', {
                'stage': 'images',
                'status': 'item_complete',
                'dish': dish_name,
                'completed': count,
                'total': len(dish_names)
            })
        socketio.emit('progress', {'stage': 'images', 'status': 'complete', 'total': len(dish_names)})

        # Step 4: Check consistency
        print("\n=== STEP 4: Checking consistency ===")
        socketio.emit('progress', {'stage': 'consistency', 'status': 'start'})
        consistency_scores = consistency_checker.check_consistency(ref_paths, generated_images)
        socketio.emit('progress', {'stage': 'consistency', 'status': 'complete'})

        # Persist metadata for export (best-effort)
        try:
            os.makedirs(Config.GENERATED_IMAGES_PATH, exist_ok=True)

            descriptions_path = os.path.join(Config.GENERATED_IMAGES_PATH, "descriptions.json")
            with open(descriptions_path, "w", encoding="utf-8") as f:
                json.dump(descriptions, f, ensure_ascii=False, indent=2)

            consistency_path = os.path.join(Config.GENERATED_IMAGES_PATH, "consistency.json")
            with open(consistency_path, "w", encoding="utf-8") as f:
                json.dump(consistency_scores, f, ensure_ascii=False, indent=2, default=float)
        except Exception as meta_err:
            print(f"Warning: Failed to write metadata for export: {meta_err}")

        # Prepare response
        results = []
        for dish_name in dish_names:
            results.append({
                'dish': dish_name,
                'description': descriptions[dish_name],
                'image_url': f"/generated/{os.path.basename(generated_images[dish_name])}",
                'consistency_score': consistency_scores[dish_name]['score'],
                'is_consistent': consistency_scores[dish_name]['consistent']
            })

        return jsonify({
            'success': True,
            'results': results,
            'style_prompt': style_prompt
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/regenerate', methods=['POST'])
def regenerate():
    """Regenerate a single dish image using existing style context."""
    try:
        data = request.get_json() or {}

        dish_name = data.get('dish')
        style_prompt = data.get('style_prompt', '')
        description = data.get('description')

        if not dish_name:
            return jsonify({'success': False, 'error': 'Missing dish name'}), 400

        if not description:
            description = desc_generator.generate_description(dish_name, style_prompt)

        safe_name = dish_name.lower().replace(' ', '_').replace('/', '_')
        output_path = os.path.join(Config.GENERATED_IMAGES_PATH, f"{safe_name}.png")

        # Reuse logo if it was previously uploaded
        logo_path = os.path.join(Config.REFERENCE_IMAGES_PATH, "logo.png")
        if not os.path.isfile(logo_path):
            logo_path = None

        image_path = image_generator.generate_image(description, style_prompt, output_path, logo_path=logo_path)

        if not image_path:
            return jsonify({'success': False, 'error': 'Image generation failed'}), 500

        image_url = f"/generated/{os.path.basename(image_path)}"

        return jsonify({
            'success': True,
            'dish': dish_name,
            'description': description,
            'image_url': image_url
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/generated/<filename>')
def serve_generated_image(filename):
    return send_from_directory(Config.GENERATED_IMAGES_PATH, filename)


@app.route('/export', methods=['GET'])
def export_assets():
    """Download all generated images and metadata as a ZIP archive."""
    try:
        os.makedirs(Config.GENERATED_IMAGES_PATH, exist_ok=True)

        buffer = BytesIO()
        with ZipFile(buffer, "w") as zf:
            # Add all PNG images in generated directory
            for name in os.listdir(Config.GENERATED_IMAGES_PATH):
                full_path = os.path.join(Config.GENERATED_IMAGES_PATH, name)
                if os.path.isfile(full_path) and name.lower().endswith(".png"):
                    zf.write(full_path, arcname=name)

            # Add metadata files if present
            for meta_name in ("descriptions.json", "consistency.json"):
                meta_path = os.path.join(Config.GENERATED_IMAGES_PATH, meta_name)
                if os.path.isfile(meta_path):
                    zf.write(meta_path, arcname=meta_name)

        buffer.seek(0)
        return send_file(
            buffer,
            as_attachment=True,
            download_name="menumuse_assets.zip",
            mimetype="application/zip",
        )

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


if __name__ == '__main__':
    # Create directories if they don't exist
    os.makedirs(Config.REFERENCE_IMAGES_PATH, exist_ok=True)
    os.makedirs(Config.GENERATED_IMAGES_PATH, exist_ok=True)

    socketio.run(app, debug=True, port=5000)

