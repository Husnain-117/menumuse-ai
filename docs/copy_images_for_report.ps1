# PowerShell script to copy images for LaTeX report
# Run this from the project root: .\docs\copy_images_for_report.ps1

$imagesDir = "docs\images"

Write-Host "Copying images for LaTeX report..." -ForegroundColor Green

# Copy reference images
Write-Host "`nCopying reference images..."
Copy-Item "data\reference_images\ref_0.jpg" "$imagesDir\ref_0.jpg" -Force
Copy-Item "data\reference_images\ref_1.jpg" "$imagesDir\ref_1.jpg" -Force
Copy-Item "data\reference_images\ref_3.jpg" "$imagesDir\ref_2.jpg" -Force

# Copy generated test images
Write-Host "Copying generated test images..."
Copy-Item "data\generated_images\test_run\margherita_pizza.png" "$imagesDir\gen_pizza.png" -Force
Copy-Item "data\generated_images\test_run\caesar_salad.png" "$imagesDir\gen_salad.png" -Force
Copy-Item "data\generated_images\test_run\tiramisu.png" "$imagesDir\gen_tiramisu.png" -Force

# Copy sample Food-101 images (if you want to show training data)
Write-Host "Copying Food-101 sample images..."
$food101Samples = Get-ChildItem "data\food101_mini\train\*\*.jpg" | Select-Object -First 8
$i = 0
foreach ($img in $food101Samples) {
    Copy-Item $img.FullName "$imagesDir\food101_sample_$i.jpg" -Force
    $i++
}

Write-Host "`nDone! Images copied to $imagesDir" -ForegroundColor Green
Write-Host "`nNext steps:" -ForegroundColor Yellow
Write-Host "1. Create a comparison image (results_comparison.png) showing reference vs generated"
Write-Host "2. Create a Food-101 samples grid (food101_samples.png) from the sample images"
Write-Host "3. Create a training loss plot (training_loss.png) from your training logs"
Write-Host "4. Create a pipeline diagram (pipeline_overview_placeholder.png)"
Write-Host "`nYou can use any image editor or Python script to create these composite images."
