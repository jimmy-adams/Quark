import os


def add_mask(value_to_mask: str):
    """
    Registers a string to be masked in GitHub Actions logs.
    """
    if value_to_mask:
        # Avoid printing the actual value here for security.
        # if value_to_mask starts with a $, expand it as an Environment Variable
        if value_to_mask.startswith("$"):
            value_to_mask = os.getenv(value_to_mask[1:].replace("{", "").replace("}", ""))
        print(f"::add-mask::{value_to_mask}")


def main():
    print("Initializing sensitive information masking action (Python).")

    custom_masks_csv = os.environ.get("INPUT_CUSTOM_MASKS", "")
    line_delimited_file_path = os.environ.get("INPUT_LINE_DELIMITED_MASKS_FILE_PATH", "")

    # Mask custom strings from CSV input
    if custom_masks_csv:
        # Split by comma, strip whitespace from each item, and filter out empty strings
        masks_list = [mask.strip() for mask in custom_masks_csv.split(',') if mask.strip()]
        if masks_list:
            print("Processing custom masks from CSV input...")
            for mask_item in masks_list:
                if len(mask_item) > 0:
                    add_mask(mask_item)

    # Mask custom strings from line-delimited file input
    if line_delimited_file_path:
        if not os.path.exists(line_delimited_file_path):
            print(f"::warning::Line-delimited masks file not found at '{line_delimited_file_path}'. Skipping.")
        else:
            try:
                with open(line_delimited_file_path, 'r', encoding='utf-8') as f:
                    print(f"Processing custom masks from line-delimited file: {line_delimited_file_path}")
                    for i, line in enumerate(f):
                        mask_item = line.strip()
                        if len(mask_item) > 0:
                            add_mask(mask_item)

            except Exception as e:
                print(f"::error::An unexpected error occurred while processing line-delimited file '{line_delimited_file_path}': {e}")

    if not custom_masks_csv and not line_delimited_file_path:
        print("::error::No custom masks provided via any input method. No values will be masked by this action.")

    print("Masking complete. Any **subsequent** log output matching registered values will be masked with '***'.")

if __name__ == "__main__":
    main()
